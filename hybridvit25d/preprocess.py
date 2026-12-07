"""
Data preparation for LiTS.

Run ONCE per stage, preferably in a CPU-only Kaggle session (costs no GPU quota):
    python preprocess.py                    # stage 1 cache -> /kaggle/working/prep
    python preprocess.py --stage tumor      # stage 2 cache -> /kaggle/working/prep_tumor
                                            # (ground-truth liver ROI + 15 mm, 1.0 x 0.7 x 0.7 mm,
                                            #  window [-100, 200] HU, binary tumour target)
Then "Save Version" and attach the output as a Dataset for every training session.

What it does (training/validation pool only; test cases are never cached --
they are read straight from the raw NIfTI at evaluation time, so metrics are
computed on the ORIGINAL grid against the ORIGINAL labels):
  1. discovers volume-N / segmentation-N pairs and reproduces the notebook split
     (random.seed(42) shuffle, 20 % held-out test, cases 48/50/51 excluded from train)
  2. builds 5 CV folds with the same rule nnU-Net v2 uses (KFold, seed 12345,
     sorted case identifiers) so fold k is comparable to your 3D nnU-Net fold k
  3. reorients with the IMAGE affine (also for the mask -> fixes the broken
     segmentation headers of cases 49/52), crops to the body, resamples to
     1.5 x 0.8 x 0.8 mm, windows to [-200, 250] HU and stores uint8
  4. keeps only the liver z-range (+ margin) for pool cases and stores sampled
     liver / tumour voxel coordinates for foreground-oversampled patch selection
"""
import glob
import json
import os
import random
import re
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from config import Config, get_config


# --------------------------------------------------------------------------- discovery / split
def _case_id(path):
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


def discover_cases(raw_root):
    files = glob.glob(os.path.join(raw_root, "**", "*.nii"), recursive=True)
    files += glob.glob(os.path.join(raw_root, "**", "*.nii.gz"), recursive=True)
    files = sorted(p for p in files if not os.path.basename(p).lower().startswith("test"))  # skip unlabeled LiTS test set
    vols = {_case_id(p): p for p in files if "volume" in os.path.basename(p).lower()}
    segs = {_case_id(p): p for p in files if "segmentation" in os.path.basename(p).lower()}
    ids = sorted(set(vols) & set(segs) - {None})
    return {i: {"image": vols[i], "label": segs[i]} for i in ids}


def make_split(case_ids, cfg: Config):
    rng = random.Random(cfg.split_seed)          # identical to random.seed(42); random.shuffle(...)
    shuffled = list(sorted(case_ids))
    rng.shuffle(shuffled)
    n_test = max(1, round(cfg.test_fraction * len(shuffled)))
    test_ids = sorted(shuffled[:n_test])
    pool = sorted(c for c in shuffled[n_test:] if c not in cfg.bad_train_cases)

    try:  # nnU-Net v2 rule: KFold(5, shuffle=True, random_state=12345) over sorted identifiers
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=12345)
        folds = []
        for tr_idx, va_idx in kf.split(pool):
            folds.append({"train": [pool[i] for i in tr_idx], "val": [pool[i] for i in va_idx]})
        rule = "nnunet_kfold_seed12345"
    except ImportError:
        perm = pool[:]
        random.Random(12345).shuffle(perm)
        chunks = [sorted(perm[i::cfg.n_folds]) for i in range(cfg.n_folds)]
        folds = [{"train": sorted(set(pool) - set(ch)), "val": ch} for ch in chunks]
        rule = "fallback_shuffle_seed12345"
    return {"test": test_ids, "pool": pool, "folds": folds, "fold_rule": rule,
            "split_seed": cfg.split_seed, "excluded_train_cases": list(cfg.bad_train_cases)}


# --------------------------------------------------------------------------- volume I/O
def load_case(img_path, seg_path=None):
    """Returns vol (Z,H,W) float32 HU, seg (Z,H,W) uint8 or None, spacing (z,y,x) mm, info."""
    img = nib.load(img_path)
    ornt = nib.orientations.io_orientation(img.affine)
    vol = img.get_fdata(dtype=np.float32)
    vol = nib.orientations.apply_orientation(vol, ornt)
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    sp = np.empty(3, dtype=np.float64)
    sp[ornt[:, 0].astype(int)] = zooms            # array axis i moves to position ornt[i, 0]
    vol = np.ascontiguousarray(vol.transpose(2, 1, 0))
    spacing = tuple(float(s) for s in sp[[2, 1, 0]])

    seg = None
    if seg_path is not None:
        s = np.asanyarray(nib.load(seg_path).dataobj)
        if s.shape[:3] != img.shape[:3]:
            raise ValueError(f"shape mismatch {img_path}: {img.shape} vs {s.shape}")
        s = np.clip(np.rint(s), 0, 2).astype(np.uint8)
        s = nib.orientations.apply_orientation(s, ornt)   # IMAGE orientation on purpose
        seg = np.ascontiguousarray(s.transpose(2, 1, 0))
    info = {"affine": img.affine, "ornt": ornt, "shape": tuple(img.shape[:3])}
    return vol, seg, spacing, info


def save_prediction_nifti(label_zhw, info, path):
    """Writes a (Z,H,W) prediction back as NIfTI in the canonical (reoriented) frame."""
    arr = np.ascontiguousarray(label_zhw.transpose(2, 1, 0)).astype(np.uint8)
    aff = info["affine"] @ nib.orientations.inv_ornt_aff(info["ornt"], info["shape"])
    nib.save(nib.Nifti1Image(arr, aff), path)


# --------------------------------------------------------------------------- geometry
def body_bbox(vol_hu, thr=-500.0, margin=4):
    mip = (vol_hu > thr).any(axis=0)
    lab, n = ndimage.label(mip)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        mip = lab == sizes.argmax()
    ys, xs = np.nonzero(mip)
    H, W = mip.shape
    if len(ys) == 0:
        return 0, H, 0, W
    return (max(0, ys.min() - margin), min(H, ys.max() + 1 + margin),
            max(0, xs.min() - margin), min(W, xs.max() + 1 + margin))


def resample(vol, out_shape, mode, device):
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None].to(device)
    if mode == "nearest":
        t = F.interpolate(t, size=tuple(out_shape), mode="nearest-exact")
    else:
        t = F.interpolate(t, size=tuple(out_shape), mode="trilinear", align_corners=False)
    return t[0, 0].cpu().numpy()


def window_to_uint8(vol_hu, lo, hi):
    v = (np.clip(vol_hu, lo, hi) - lo) / (hi - lo)
    return np.rint(v * 255.0).astype(np.uint8)


def _resample_and_window(v, spacing, cfg: Config, device, seg=None):
    target = (cfg.spacing_z, cfg.spacing_xy, cfg.spacing_xy)
    rs_shape = tuple(max(1, int(round(n * s / t))) for n, s, t in zip(v.shape, spacing, target))
    u8 = window_to_uint8(resample(v, rs_shape, "linear", device), cfg.hu_min, cfg.hu_max)
    s = None if seg is None else resample(seg, rs_shape, "nearest", device).astype(np.uint8)
    return u8, s, rs_shape


def preprocess_volume(vol_hu, spacing, cfg: Config, device, seg=None):
    """Stage 1: crop to the body in-plane, keep all slices."""
    y0, y1, x0, x1 = body_bbox(vol_hu)
    v = vol_hu[:, y0:y1, x0:x1]
    u8, s, rs_shape = _resample_and_window(v, spacing, cfg, device,
                                           None if seg is None else seg[:, y0:y1, x0:x1])
    meta = {"bbox": [int(y0), int(y1), int(x0), int(x1)],
            "orig_shape": [int(n) for n in vol_hu.shape],
            "crop_shape": [int(n) for n in v.shape],
            "rs_shape": [int(n) for n in rs_shape],
            "spacing": [float(x) for x in spacing]}
    return u8, s, meta


def roi_bbox_3d(mask, spacing, margin_mm):
    """Bounding box (z0,z1,y0,y1,x0,x1) of `mask` enlarged by margin_mm per axis; None if empty."""
    if not mask.any():
        return None
    box = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        idx = np.nonzero(mask.any(axis=other))[0]
        m = int(np.ceil(margin_mm / spacing[ax]))
        box += [max(0, int(idx.min()) - m), min(mask.shape[ax], int(idx.max()) + 1 + m)]
    return box


def preprocess_roi(vol_hu, spacing, box, cfg: Config, device, seg=None):
    """Stage 2: crop to a 3D liver ROI and resample to the (finer) stage-2 grid."""
    z0, z1, y0, y1, x0, x1 = box
    v = vol_hu[z0:z1, y0:y1, x0:x1]
    u8, s, rs_shape = _resample_and_window(v, spacing, cfg, device,
                                           None if seg is None else seg[z0:z1, y0:y1, x0:x1])
    meta = {"roi": [int(b) for b in box], "orig_shape": [int(n) for n in vol_hu.shape],
            "crop_shape": [int(n) for n in v.shape], "rs_shape": [int(n) for n in rs_shape],
            "spacing": [float(x) for x in spacing]}
    return u8, s, meta


def _sample_coords(mask, n_max, rng):
    idx = np.argwhere(mask)
    if len(idx) > n_max:
        idx = idx[rng.choice(len(idx), n_max, replace=False)]
    return idx.astype(np.int32)


# --------------------------------------------------------------------------- main
def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def main():
    cfg = get_config()
    os.makedirs(cfg.prep_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    cases = discover_cases(cfg.raw_root)
    print(f"[prep] {len(cases)} matched cases (LiTS train = 131)")
    if len(cases) < 130:
        print("[prep] WARNING: fewer cases than expected -- check the attached datasets")
    split = make_split(list(cases), cfg)
    split["paths"] = {str(k): v for k, v in cases.items()}
    _atomic_json(split, os.path.join(cfg.prep_dir, "split.json"))
    print(f"[prep] pool={len(split['pool'])}  test={len(split['test'])}  folds rule={split['fold_rule']}")

    index_path = os.path.join(cfg.prep_dir, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    rng = np.random.default_rng(0)

    for n, cid in enumerate(split["pool"]):
        key = str(cid)
        if key in index and os.path.exists(os.path.join(cfg.prep_dir, f"{key}_img.npy")):
            continue
        t0 = time.time()
        vol, seg, spacing, _ = load_case(cases[cid]["image"], cases[cid]["label"])
        if cfg.stage == "tumor":
            box = roi_bbox_3d(seg > 0, spacing, cfg.roi_margin_mm)
            if box is None:
                print(f"[prep] case {cid}: no liver in ground truth -- skipped")
                continue
            u8, s3, meta = preprocess_roi(vol, spacing, box, cfg, device, seg)
            del vol, seg
            z0, z1 = 0, u8.shape[0]
            s = (s3 == 2).astype(np.uint8)            # binary target: tumour vs everything else
            liver_mask, tumor_mask = s3 > 0, s3 == 2
        else:
            u8, s3, meta = preprocess_volume(vol, spacing, cfg, device, seg)
            del vol, seg
            liver_z = np.nonzero((s3 > 0).any(axis=(1, 2)))[0]
            if len(liver_z):
                z0 = max(0, int(liver_z.min()) - cfg.train_z_margin)
                z1 = min(s3.shape[0], int(liver_z.max()) + 1 + cfg.train_z_margin)
            else:
                z0, z1 = 0, s3.shape[0]
            s = s3
            liver_mask, tumor_mask = s3 > 0, s3 == 2
        u8, s = np.ascontiguousarray(u8[z0:z1]), np.ascontiguousarray(s[z0:z1])
        liver_mask, tumor_mask = liver_mask[z0:z1], tumor_mask[z0:z1]

        np.save(os.path.join(cfg.prep_dir, f"{key}_img.npy"), u8)
        np.save(os.path.join(cfg.prep_dir, f"{key}_seg.npy"), s)
        np.savez_compressed(os.path.join(cfg.prep_dir, f"{key}_fg.npz"),
                            liver=_sample_coords(liver_mask, 4000, rng),
                            tumor=_sample_coords(tumor_mask, 4000, rng))
        meta.update({"stage": cfg.stage, "z_range": [z0, z1], "stored_shape": list(u8.shape),
                     "n_tumor_vox": int(tumor_mask.sum()), "n_liver_vox": int(liver_mask.sum())})
        index[key] = meta
        _atomic_json(index, index_path)
        print(f"[prep] {n + 1}/{len(split['pool'])} case {cid}: stored {u8.shape} "
              f"({u8.nbytes / 2**20:.0f} MB) in {time.time() - t0:.1f}s")

    total = sum(os.path.getsize(os.path.join(cfg.prep_dir, f)) for f in os.listdir(cfg.prep_dir))
    print(f"[prep] done. cache size = {total / 2**30:.2f} GB")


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
