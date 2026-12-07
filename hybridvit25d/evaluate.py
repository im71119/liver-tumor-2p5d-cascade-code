"""
Final evaluation on the ORIGINAL voxel grid (reportable numbers).

    # stage 1 only, held-out test, 5-fold ensemble
    python evaluate.py --eval_split test --eval_folds 0,1,2,3,4
    # two-stage cascade (also re-reports stage 1 alone in the same pass -> ablation for free)
    python evaluate.py --eval_split test --eval_folds 0,1,2,3,4 --cascade_run_name cascade_tumor
    # cross-validation numbers for one fold
    python evaluate.py --eval_split val --fold 3 --cascade_run_name cascade_tumor

Writes <out_dir>/<run_name>/eval_.../per_case.csv (resumable: finished cases are
skipped) and summary.json per variant: mean +- std, tumour metrics on
tumour-positive cases, LiTS global Dice and lesion-wise detection.
"""
import json
import os
import time

import pandas as pd
import torch

from config import Config, config_from_dict, get_config, parse_fold_list
from inference import predict_case
from metrics import GlobalAccumulator, lesion_detection, structure_metrics
from model import build_model
from preprocess import save_prediction_nifti

INFERENCE_KEYS = ("tta_flip", "sw_batch", "sw_overlap", "amp", "channels_last", "postprocess")


def load_models(cfg: Config, run_name, folds, device):
    """Loads best.pt of each fold of `run_name`; returns (models, that run's config)."""
    models, run_cfg = [], None
    for f in folds:
        d = os.path.join(cfg.out_dir, run_name, f"fold_{f}")
        with open(os.path.join(d, "config.json")) as fh:
            fcfg = config_from_dict(json.load(fh))
        for k in INFERENCE_KEYS:                   # inference settings come from the command line
            setattr(fcfg, k, getattr(cfg, k))
        fcfg.pretrained_encoder = False            # weights come from the checkpoint
        m = build_model(fcfg).to(device)
        ck = torch.load(os.path.join(d, "best.pt"), map_location=device, weights_only=False)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()})
        if fcfg.channels_last:
            m = m.to(memory_format=torch.channels_last)
        m.eval()
        models.append(m)
        run_cfg = run_cfg or fcfg
        print(f"[eval] {run_name} fold {f}: best epoch {ck['epoch']} val score {ck['score']:.4f}")
    return models, run_cfg


def summarise(df):
    out = {}
    for s in ["liver", "tumor"]:
        d = df[df.structure == s]
        block = {k: [float(d[k].mean()), float(d[k].std())] for k in
                 ["dice", "iou", "precision", "recall", "hd95", "assd"]}
        block["n_cases"] = int(len(d))
        block["hd95_nan_cases"] = int(d.hd95.isna().sum())
        acc = GlobalAccumulator()
        for _, r in d.iterrows():
            acc.add(r)
        block.update(acc.summary())
        if s == "tumor":
            pos = d[~d.gt_empty.astype(bool)]
            block["tumor_positive_cases"] = {k: [float(pos[k].mean()), float(pos[k].std())] for k in
                                             ["dice", "precision", "recall", "hd95", "assd"]}
            block["tumor_positive_cases"]["n_cases"] = int(len(pos))
            n_les, n_det = int(d.n_lesions.sum()), int(d.n_detected.sum())
            block["lesion_detection"] = dict(n_lesions=n_les, n_detected=n_det,
                                             lesion_sensitivity=n_det / max(n_les, 1),
                                             fp_components_per_case=float(d.n_fp_components.mean()))
        out[s] = block
    return out


def main():
    cfg = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = parse_fold_list(cfg.eval_folds, cfg.fold)
    c_folds = parse_fold_list(cfg.cascade_folds, -1) if cfg.cascade_folds else folds
    with open(os.path.join(cfg.prep_dir, "split.json")) as fh:
        split = json.load(fh)
    case_ids = split["test"] if cfg.eval_split == "test" else split["folds"][cfg.fold]["val"]
    paths = split["paths"]

    tag = f"eval_{cfg.eval_split}_folds{'-'.join(map(str, folds))}"
    if cfg.cascade_run_name:
        tag += f"_cascade-{cfg.cascade_run_name}"
    out_dir = os.path.join(cfg.out_dir, cfg.run_name, tag)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "per_case.csv")
    done = set(pd.read_csv(csv_path).case.astype(int)) if os.path.exists(csv_path) else set()

    models, run_cfg = load_models(cfg, cfg.run_name, folds, device)
    run_cfg.cascade_dilate_vox = cfg.cascade_dilate_vox
    tumor_models, tumor_cfg = (load_models(cfg, cfg.cascade_run_name, c_folds, device)
                               if cfg.cascade_run_name else (None, None))

    for i, cid in enumerate(case_ids):
        if cid in done:
            continue
        t0 = time.time()
        p = paths[str(cid)]
        preds, gt, spacing, info = predict_case(models, p["image"], run_cfg, device, p["label"],
                                                tumor_models, tumor_cfg)
        t_inf = time.time() - t0
        rows = []
        for variant, pred in preds.items():
            for name, pm, gm in [("liver", pred > 0, gt > 0), ("tumor", pred == 2, gt == 2)]:
                m = structure_metrics(pm, gm, spacing)
                if name == "tumor":
                    m.update(lesion_detection(pm, gm))
                m.update(case=cid, variant=variant, structure=name, inference_s=round(t_inf, 1))
                rows.append(m)
            if cfg.save_pred_nifti:
                save_prediction_nifti(pred, info, os.path.join(out_dir, f"pred_{variant}_{cid:03d}.nii.gz"))
        pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        msg = " | ".join(f"{r['variant']} {r['structure']} {r['dice']:.4f}" for r in rows)
        print(f"[eval] {i + 1}/{len(case_ids)} case {cid}: {msg} | {time.time() - t0:.0f}s", flush=True)

    df = pd.read_csv(csv_path)
    summary = {v: summarise(df[df.variant == v]) for v in df.variant.unique()}
    summary["folds"], summary["cascade_folds"], summary["split"] = folds, c_folds, cfg.eval_split
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    for v in df.variant.unique():
        t = summary[v]["tumor"]
        print(f"[eval] {v}: liver Dice {summary[v]['liver']['dice'][0]:.4f} | tumour Dice per-case "
              f"{t['dice'][0]:.4f}, positive-cases {t['tumor_positive_cases']['dice'][0]:.4f}, "
              f"global {t['dice_global']:.4f}, recall {t['recall_global']:.4f}, "
              f"lesion sensitivity {t['lesion_detection']['lesion_sensitivity']:.3f}")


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
