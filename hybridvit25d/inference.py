"""
2.5D sliding-window inference, two-stage cascade fusion, (Gaussian-weighted, optional flip TTA), fold
ensembling, resampling back to the original grid and anatomical post-processing.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from config import Config
from dataset import to_model_input
from preprocess import load_case, preprocess_roi, preprocess_volume, roi_bbox_3d


def _gaussian(ps, device, sigma_scale=0.125):
    ax = torch.arange(ps, dtype=torch.float32, device=device) - (ps - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * (ps * sigma_scale) ** 2))
    w = torch.outer(g, g)
    return (w / w.max()).clamp_min(1e-3)


def _starts(size, ps, step):
    if size <= ps:
        return [0]
    n = math.ceil((size - ps) / step) + 1
    return [int(round(i * (size - ps) / (n - 1))) for i in range(n)]


def _forward_probs(models, x, cfg: Config, amp, tta):
    """x: (N, Cin, ps, ps) float in [0,1]. Returns averaged softmax (N, C, ps, ps) float32."""
    x = to_model_input(x)
    if cfg.channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    flips = [None, (-1,), (-2,)] if tta else [None]
    acc = None
    for model in models:
        for f in flips:
            xi = x if f is None else torch.flip(x, f)
            with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
                logits = model(xi)
            p = logits.float().softmax(1)
            if f is not None:
                p = torch.flip(p, f)
            acc = p if acc is None else acc + p
    return acc / (len(models) * len(flips))


@torch.no_grad()
def predict_volume(models, vol_u8, cfg: Config, device, as_labels=False, tta=None):
    """vol_u8: (Z,H,W) uint8 on the preprocessed grid.
    Returns (C,Z,H,W) float16 probabilities, or (Z,H,W) uint8 labels if as_labels."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    for m in models:
        m.eval()
    amp = cfg.amp and device.type == "cuda"
    tta = cfg.tta_flip if tta is None else tta
    Z, H, W = vol_u8.shape
    ps, k, C = cfg.patch_size, cfg.n_context, cfg.num_classes
    vol = torch.from_numpy(np.ascontiguousarray(vol_u8)).to(device).half().div_(255.0)
    ph, pw = max(ps - H, 0), max(ps - W, 0)
    if ph or pw:
        vol = F.pad(vol, (0, pw, 0, ph))
    Hp, Wp = vol.shape[1:]
    step = max(1, int(ps * (1 - cfg.sw_overlap)))
    wins = [(y, x) for y in _starts(Hp, ps, step) for x in _starts(Wp, ps, step)]
    gw = _gaussian(ps, device)
    norm = torch.zeros(Hp, Wp, device=device)
    for y, x in wins:
        norm[y:y + ps, x:x + ps] += gw

    out = np.zeros((Z, H, W), np.uint8) if as_labels else np.zeros((C, Z, H, W), np.float16)
    offsets = torch.arange(-k, k + 1, device=device)
    for z0 in range(0, Z, cfg.sw_batch):
        z1 = min(z0 + cfg.sw_batch, Z)
        zi = (torch.arange(z0, z1, device=device)[:, None] + offsets[None]).clamp_(0, Z - 1)
        stacks = vol[zi]                                   # (n, 2k+1, Hp, Wp)
        acc = torch.zeros(z1 - z0, C, Hp, Wp, device=device)
        for y, x in wins:
            p = _forward_probs(models, stacks[:, :, y:y + ps, x:x + ps].float(), cfg, amp, tta)
            acc[:, :, y:y + ps, x:x + ps] += p * gw
        acc = (acc / norm)[:, :, :H, :W]
        if as_labels:
            out[z0:z1] = acc.argmax(1).to(torch.uint8).cpu().numpy()
        else:
            out[:, z0:z1] = acc.permute(1, 0, 2, 3).half().cpu().numpy()
    return out


@torch.no_grad()
def resample_probs_to_labels(probs, out_shape, device):
    """Class-wise trilinear resampling of probabilities, then a running argmax
    (keeps GPU memory at ~2 volumes regardless of the number of classes)."""
    best, label = None, None
    for c in range(probs.shape[0]):
        t = torch.from_numpy(probs[c]).to(device).float()[None, None]
        r = F.interpolate(t, size=tuple(out_shape), mode="trilinear", align_corners=False)[0, 0]
        if best is None:
            best, label = r, torch.zeros_like(r, dtype=torch.uint8)
        else:
            m = r > best
            label[m] = c
            best = torch.maximum(best, r)
        del t, r
    return label.cpu().numpy()


def postprocess(label, keep_frac=0.2):
    """Keep liver-like components (>= keep_frac of the largest foreground
    component), drop tumour outside them, fill enclosed holes as liver."""
    fg = label > 0
    if not fg.any():
        return label
    lab, n = ndimage.label(fg)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep_ids = np.nonzero(sizes >= keep_frac * sizes.max())[0]
        fg = np.isin(lab, keep_ids)
    out = np.where(fg, label, 0).astype(np.uint8)
    holes = ndimage.binary_fill_holes(fg) & ~fg
    out[holes] = 1
    return out


@torch.no_grad()
def stage1_labels(models, vol, spacing, cfg: Config, device):
    """Stage 1 on the whole abdomen -> (Z,H,W) uint8 {0,1,2} on the original grid."""
    u8, _, meta = preprocess_volume(vol, spacing, cfg, device)
    probs = predict_volume(models, u8, cfg, device)
    crop_lab = resample_probs_to_labels(probs, meta["crop_shape"], device)
    pred = np.zeros(meta["orig_shape"], np.uint8)
    y0, y1, x0, x1 = meta["bbox"]
    pred[:, y0:y1, x0:x1] = crop_lab
    return postprocess(pred) if cfg.postprocess else pred


@torch.no_grad()
def stage2_tumor(models, vol, spacing, box, cfg2: Config, device):
    """Stage 2 inside the liver ROI (finer grid) -> boolean tumour mask of ROI shape."""
    u8, _, meta = preprocess_roi(vol, spacing, box, cfg2, device)
    probs = predict_volume(models, u8, cfg2, device)
    return resample_probs_to_labels(probs, meta["crop_shape"], device) == 1


def fuse_cascade(stage1, tumor_roi, box, dilate_vox=3):
    """Liver (incl. tumour) extent comes from stage 1; tumour labels come from stage 2,
    restricted to the (slightly dilated) stage-1 liver to suppress extra-hepatic false positives."""
    z0, z1, y0, y1, x0, x1 = box
    out = (stage1 > 0).astype(np.uint8)
    roi_out = out[z0:z1, y0:y1, x0:x1]                       # view into `out`
    allowed = roi_out > 0
    if dilate_vox > 0:
        allowed = ndimage.binary_dilation(allowed, iterations=dilate_vox)
    roi_out[tumor_roi & allowed] = 2
    return out


@torch.no_grad()
def predict_case(models, img_path, cfg: Config, device, seg_path=None,
                 tumor_models=None, tumor_cfg: Config = None):
    """Full pipeline for one raw NIfTI case, evaluated on the ORIGINAL (reoriented) grid.
    Returns ({"stage1": pred[, "cascade": pred]}, gt, spacing, info)."""
    vol, gt, spacing, info = load_case(img_path, seg_path)
    preds = {"stage1": stage1_labels(models, vol, spacing, cfg, device)}
    if tumor_models:
        box = roi_bbox_3d(preds["stage1"] > 0, spacing, tumor_cfg.roi_margin_mm)
        if box is None:                                      # stage 1 found no liver
            preds["cascade"] = preds["stage1"].copy()
        else:
            t = stage2_tumor(tumor_models, vol, spacing, box, tumor_cfg, device)
            preds["cascade"] = fuse_cascade(preds["stage1"], t, box, cfg.cascade_dilate_vox)
    return preds, gt, spacing, info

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
