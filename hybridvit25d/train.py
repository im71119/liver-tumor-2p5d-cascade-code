"""
Training loop: AdamW + warm-up + cosine annealing with warm restarts, AMP,
restart-aware early stopping, Kaggle time-budget guard, disk-light checkpoints.

    python train.py --fold 0                              # stage 1 (liver + tumour)
    python train.py --stage tumor --fold 0                # stage 2 (tumour in liver ROI)
    python train.py --train_folds 0,1 --resume_from /kaggle/input/<prev-output>/runs

Checkpoints per fold (never more than two model files on disk):
    best.pt  weights only, fp16            (~25 MB)  -> used for evaluation
    last.pt  full resumable training state (~150 MB) -> overwritten atomically
"""
import csv
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch

from config import Config, fold_dir, get_config, parse_fold_list, save_config
from dataset import GPUAugmenter, build_train_loader, load_val_cases, to_model_input
from inference import predict_volume
from losses import build_loss
from metrics import dice_from_masks
from model import build_model, count_params, param_groups

# Shared across several `python train.py` calls in one Kaggle session: set
# os.environ["KAGGLE_SESSION_START"] = str(time.time()) in the first notebook cell.
SESSION_START = float(os.environ.get("KAGGLE_SESSION_START", time.time()))
HIST_FIELDS = ["epoch", "train_loss", "lr", "dice_liver", "dice_tumor", "dice_tumor_global",
               "recall_tumor_global", "precision_tumor_global", "score", "time_s"]


# --------------------------------------------------------------------------- utilities
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class WarmupCosineRestarts:
    """Stateless LR schedule evaluated at a fractional epoch t (per-iteration updates).
    Linear warm-up, then SGDR cycles of length T0, T0*Tmult, ... whose peak decays
    by `decay` at every restart. Being a pure function of t makes resuming exact."""

    def __init__(self, base_lr, min_lr, warmup, t0, tmult, decay):
        self.base_lr, self.min_lr, self.warmup = base_lr, min_lr, warmup
        self.t0, self.tmult, self.decay = t0, tmult, decay

    def cycle(self, t):
        """Returns (cycle index, fraction of the cycle completed); cycle -1 = warm-up."""
        if t < self.warmup:
            return -1, t / max(self.warmup, 1e-8)
        t -= self.warmup
        i, length = 0, float(self.t0)
        while t >= length:
            t -= length
            length *= self.tmult
            i += 1
        return i, t / length

    def lr(self, t):
        i, frac = self.cycle(t)
        if i < 0:
            return self.min_lr + (self.base_lr - self.min_lr) * frac
        peak = self.base_lr * self.decay ** i
        return self.min_lr + 0.5 * (peak - self.min_lr) * (1 + math.cos(math.pi * frac))


class EarlyStopping:
    """Restart-aware early stopping.
    A warm restart deliberately raises the LR and temporarily worsens validation,
    so naive patience would kill training right after every restart. Here the
    patience counter only advances in the low-LR half of a cycle (the exploitation
    phase); the best checkpoint is still updated on ANY improvement."""

    def __init__(self, patience, min_delta, low_lr_frac):
        self.patience, self.min_delta, self.low_lr_frac = patience, min_delta, low_lr_frac
        self.best = -float("inf")
        self.ref = -float("inf")
        self.bad = 0
        self.best_epoch = -1

    def step(self, score, epoch, cycle_idx, cycle_frac):
        improved = score > self.best
        if improved:
            self.best, self.best_epoch = score, epoch
        if score > self.ref + self.min_delta:
            self.ref, self.bad = score, 0
        elif cycle_idx >= 0 and cycle_frac >= self.low_lr_frac:
            self.bad += 1
        return improved, self.bad >= self.patience

    def state_dict(self):
        return dict(best=self.best, ref=self.ref, bad=self.bad, best_epoch=self.best_epoch)

    def load_state_dict(self, d):
        self.best, self.ref, self.bad, self.best_epoch = d["best"], d["ref"], d["bad"], d["best_epoch"]


# --------------------------------------------------------------------------- train / validate
def train_one_epoch(model, loader, loss_fn, opt, scaler, sched, aug, cfg, epoch, device):
    model.train()
    amp = cfg.amp and device.type == "cuda"
    n_iter, total, nonfinite = len(loader), 0.0, 0
    for i, (x, y) in enumerate(loader):
        lr = sched.lr(epoch + i / n_iter)
        for g in opt.param_groups:
            g["lr"] = lr
        x = x.to(device, non_blocking=True).float().div_(255.0)
        y = y.to(device, non_blocking=True).long()
        x, y = aug(x, y)
        x = to_model_input(x)
        if cfg.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss = loss_fn(out, y)
        if not torch.isfinite(loss):
            nonfinite += 1
            opt.zero_grad(set_to_none=True)
            if nonfinite > 10:
                raise RuntimeError("more than 10 non-finite losses in one epoch -- lower lr")
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        total += loss.item()
    return total / max(n_iter - nonfinite, 1), lr


@torch.no_grad()
def validate(model, val_cases, cfg, device):
    """Fast per-epoch validation on the cached volumes (stage-1: liver z-range on the
    1.5 mm grid; stage-2: ground-truth liver ROI). Reportable metrics come from evaluate.py."""
    tumor_label = cfg.num_classes - 1          # 2 in stage 1, 1 in stage 2
    liver, tumor = [], []
    tp = fp = fn = 0
    for _, img, seg in val_cases:
        pred = predict_volume(model, img, cfg, device, as_labels=True, tta=False)
        if cfg.stage == "liver":
            liver.append(dice_from_masks(pred > 0, seg > 0))
        p_t, g_t = pred == tumor_label, seg == tumor_label
        tp += int(np.count_nonzero(p_t & g_t))
        fp += int(np.count_nonzero(p_t & ~g_t))
        fn += int(np.count_nonzero(~p_t & g_t))
        if g_t.any():                      # per-case tumour Dice on tumour-positive cases only
            tumor.append(dice_from_masks(p_t, g_t))
    res = dict(dice_liver=float(np.mean(liver)) if liver else float("nan"),
               dice_tumor=float(np.mean(tumor)) if tumor else 0.0,
               dice_tumor_global=2 * tp / max(2 * tp + fp + fn, 1),
               recall_tumor_global=tp / max(tp + fn, 1),
               precision_tumor_global=tp / max(tp + fp, 1))
    if cfg.stage == "liver":
        res["score"] = cfg.val_liver_weight * res["dice_liver"] + (1 - cfg.val_liver_weight) * res["dice_tumor"]
    else:   # stage 2: per-case Dice (rewards small lesions) + global Dice (penalises false positives)
        res["score"] = 0.5 * res["dice_tumor"] + 0.5 * res["dice_tumor_global"]
    return res


def _restore_from_previous(cfg, fold, out):
    if not cfg.resume_from:
        return
    src = os.path.join(cfg.resume_from, cfg.run_name, f"fold_{fold}")
    if os.path.isdir(src) and not os.path.exists(os.path.join(out, "last.pt")):
        for f in os.listdir(src):
            s = os.path.join(src, f)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(out, f))
        print(f"[fold {fold}] restored previous session files from {src}")


# --------------------------------------------------------------------------- one fold
def run_fold(cfg: Config, fold: int, device):
    out = fold_dir(cfg, fold)
    os.makedirs(out, exist_ok=True)
    _restore_from_previous(cfg, fold, out)
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"[fold {fold}] already finished -- skipping")
        return True

    cfg.fold = fold
    save_config(cfg, os.path.join(out, "config.json"))
    set_seed(cfg.seed + fold)
    with open(os.path.join(cfg.prep_dir, "split.json")) as fh:
        split = json.load(fh)
    train_ids, val_ids = split["folds"][fold]["train"], split["folds"][fold]["val"]
    print(f"[fold {fold}] train={len(train_ids)} val={len(val_ids)}")

    loader = build_train_loader(cfg, train_ids)
    val_cases = load_val_cases(cfg, val_ids)
    model = build_model(cfg).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    print(f"[fold {fold}] params: {count_params(model) / 1e6:.2f} M")

    loss_fn = build_loss(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.999))
    scaler = make_scaler(cfg.amp and device.type == "cuda")
    sched = WarmupCosineRestarts(cfg.lr, cfg.min_lr, cfg.warmup_epochs, cfg.restart_t0,
                                 cfg.restart_tmult, cfg.restart_decay)
    stopper = EarlyStopping(cfg.es_patience, cfg.es_min_delta, cfg.es_low_lr_frac)
    aug = GPUAugmenter()
    start_epoch = 0

    last_path, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        stopper.load_state_dict(ck["stopper"])
        start_epoch = ck["epoch"]
        print(f"[fold {fold}] resumed at epoch {start_epoch} (best {stopper.best:.4f} @ {stopper.best_epoch})")

    hist_path = os.path.join(out, "history.csv")
    budget_s = cfg.time_budget_h * 3600
    epoch_times = []
    finished = False
    for epoch in range(start_epoch, cfg.max_epochs):
        t0 = time.time()
        tr_loss, lr = train_one_epoch(model, loader, loss_fn, opt, scaler, sched, aug, cfg, epoch, device)
        row = dict(epoch=epoch, train_loss=round(tr_loss, 5), lr=lr)
        stop = False
        if (epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.max_epochs:
            v = validate(model, val_cases, cfg, device)
            row.update({k: round(val, 5) for k, val in v.items()})
            c_idx, c_frac = sched.cycle(epoch + 1)
            improved, stop = stopper.step(v["score"], epoch, c_idx, c_frac)
            if improved:
                sd = {k: (t.half() if t.is_floating_point() else t) for k, t in model.state_dict().items()}
                atomic_save({"model": sd, "epoch": epoch, "score": v["score"], "val": v}, best_path)
        row["time_s"] = round(time.time() - t0, 1)
        epoch_times.append(time.time() - t0)

        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scaler": scaler.state_dict(), "stopper": stopper.state_dict(),
                     "epoch": epoch + 1}, last_path)
        new_file = not os.path.exists(hist_path)
        with open(hist_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=HIST_FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)

        print(f"[fold {fold}] ep {epoch:3d} loss {tr_loss:.4f} lr {lr:.2e} "
              f"liver {row.get('dice_liver', float('nan')):.4f} tumor {row.get('dice_tumor', float('nan')):.4f} "
              f"tumorRecall {row.get('recall_tumor_global', float('nan')):.4f} "
              f"best {stopper.best:.4f}@{stopper.best_epoch} patience {stopper.bad}/{cfg.es_patience} "
              f"{row['time_s']:.0f}s | disk {free_gb(out):.1f} GB free", flush=True)

        if stop:
            print(f"[fold {fold}] early stopping at epoch {epoch}")
            finished = True
            break
        if epoch + 1 == cfg.max_epochs:
            finished = True
            break
        elapsed = time.time() - SESSION_START
        if elapsed + 1.5 * np.mean(epoch_times[-5:]) > budget_s:
            print(f"[fold {fold}] time budget reached after {elapsed / 3600:.2f} h -- last.pt saved; "
                  f"re-run with --resume_from pointing at this output to continue")
            return False

    if finished:
        if os.path.exists(last_path):
            os.remove(last_path)          # frees ~150 MB; best.pt is all evaluation needs
        open(os.path.join(out, "DONE"), "w").write(json.dumps(stopper.state_dict()))
        print(f"[fold {fold}] finished. best score {stopper.best:.4f} at epoch {stopper.best_epoch}")
    return finished


def main():
    cfg = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
    for fold in parse_fold_list(cfg.train_folds, cfg.fold):
        if not run_fold(cfg, fold, device):
            break


if __name__ == "__main__":
    main()

Output
more_vert
arrow_right
folder

__pycache__

arrow_right
folder

prep_eval

arrow_right
folder

runs
