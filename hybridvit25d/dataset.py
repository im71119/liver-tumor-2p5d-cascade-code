"""
2.5D data loading.

Why 2.5D (5 adjacent slices -> 5 input channels, predict the centre slice):
  * cross-slice context along z at ~2D cost (tumour boundaries, vessel vs lesion)
  * batch 16 of 256x256 patches trains fast on a T4/P100 with AMP
  * inference is minutes per test set instead of hours (3D sliding window)
  * volumes are resampled to 1.5 mm slices, so the 5-slice stack always spans
    the same physical 6 mm regardless of the scanner's original slice thickness

CPU workers only slice uint8 memory-mapped arrays (Kaggle gives 4 weak cores);
all augmentation runs on the GPU (GPUAugmenter).
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import Config


def to_model_input(x_float01: torch.Tensor) -> torch.Tensor:
    """Shared normalisation for training and inference: [0,1] -> [-1,1]."""
    return x_float01 * 2.0 - 1.0


def _worker_init(_):
    np.random.seed(torch.initial_seed() % 2**32)


def _crop(arr, zs, y0, x0, ps):
    out = np.zeros((len(zs), ps, ps), dtype=arr.dtype)
    H, W = arr.shape[1:]
    ys0, ys1 = max(y0, 0), min(y0 + ps, H)
    xs0, xs1 = max(x0, 0), min(x0 + ps, W)
    if ys1 > ys0 and xs1 > xs0:
        out[:, ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = arr[zs, ys0:ys1, xs0:xs1]
    return out


class LiTS25DTrainDataset(Dataset):
    """Infinite-style dataset: each item is a randomly sampled 2.5D patch.

    Sampling: p_tumor centred on a tumour voxel, p_liver on a liver voxel,
    the rest uniformly random -> the network sees small lesions every batch
    without ignoring background context (false-positive control).
    """

    def __init__(self, prep_dir, case_ids, cfg: Config):
        with open(os.path.join(prep_dir, "index.json")) as fh:
            index = json.load(fh)
        self.prep_dir = prep_dir
        self.cases = [str(c) for c in case_ids if str(c) in index]
        missing = [c for c in case_ids if str(c) not in index]
        if missing:
            print(f"[data] WARNING: {len(missing)} cases missing from cache: {missing[:10]}")
        self.k, self.ps = cfg.n_context, cfg.patch_size
        self.p_tumor, self.p_liver = cfg.p_tumor, cfg.p_liver
        self.length = cfg.iters_per_epoch * cfg.batch_size
        self._cache = {}

    def __len__(self):
        return self.length

    def _get(self, key):
        if key not in self._cache:
            img = np.load(os.path.join(self.prep_dir, f"{key}_img.npy"), mmap_mode="r")
            seg = np.load(os.path.join(self.prep_dir, f"{key}_seg.npy"), mmap_mode="r")
            fg = np.load(os.path.join(self.prep_dir, f"{key}_fg.npz"))
            self._cache[key] = (img, seg, fg["liver"], fg["tumor"])
        return self._cache[key]

    def __getitem__(self, _):
        key = self.cases[np.random.randint(len(self.cases))]
        img, seg, liver_xyz, tumor_xyz = self._get(key)
        Z, H, W = img.shape
        r = np.random.rand()
        if r < self.p_tumor and len(tumor_xyz):
            z, y, x = tumor_xyz[np.random.randint(len(tumor_xyz))]
        elif r < self.p_tumor + self.p_liver and len(liver_xyz):
            z, y, x = liver_xyz[np.random.randint(len(liver_xyz))]
        else:
            z, y, x = np.random.randint(Z), np.random.randint(H), np.random.randint(W)
        j = self.ps // 4                                  # jitter: lesion not always centred
        y = int(y) + np.random.randint(-j, j + 1)
        x = int(x) + np.random.randint(-j, j + 1)
        y0, x0 = y - self.ps // 2, x - self.ps // 2
        zs = np.clip(np.arange(int(z) - self.k, int(z) + self.k + 1), 0, Z - 1)
        x_patch = _crop(img, zs, y0, x0, self.ps)
        y_patch = _crop(seg, np.array([int(z)]), y0, x0, self.ps)[0]
        return torch.from_numpy(x_patch), torch.from_numpy(y_patch)


def build_train_loader(cfg: Config, train_ids):
    ds = LiTS25DTrainDataset(cfg.prep_dir, train_ids, cfg)
    nw = cfg.num_workers
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=nw,
                      pin_memory=torch.cuda.is_available(), drop_last=True,
                      persistent_workers=nw > 0, worker_init_fn=_worker_init,
                      prefetch_factor=4 if nw > 0 else None)


def load_val_cases(cfg: Config, val_ids):
    """Loads the cached (resampled, liver-range) validation volumes into RAM."""
    with open(os.path.join(cfg.prep_dir, "index.json")) as fh:
        index = json.load(fh)
    out = []
    for c in val_ids:
        key = str(c)
        if key not in index:
            continue
        img = np.load(os.path.join(cfg.prep_dir, f"{key}_img.npy"))
        seg = np.load(os.path.join(cfg.prep_dir, f"{key}_seg.npy"))
        out.append((key, img, seg))
    return out


class GPUAugmenter:
    """Batched spatial + intensity augmentation on the GPU.

    Spatial (shared by image and mask): rotation, isotropic scaling, flips.
    Intensity (image only): contrast, brightness, gamma, Gaussian noise.
    """

    def __init__(self, p_spatial=0.7, max_rot_deg=15.0, scale=(0.85, 1.25), p_flip=0.5,
                 p_contrast=0.4, p_brightness=0.4, p_gamma=0.3, p_noise=0.2):
        self.p_spatial, self.max_rot = p_spatial, math.radians(max_rot_deg)
        self.scale, self.p_flip = scale, p_flip
        self.p_contrast, self.p_brightness = p_contrast, p_brightness
        self.p_gamma, self.p_noise = p_gamma, p_noise

    @torch.no_grad()
    def __call__(self, x, y):
        B, dev = x.shape[0], x.device
        on = torch.rand(B, device=dev) < self.p_spatial
        ang = (torch.rand(B, device=dev) * 2 - 1) * self.max_rot
        sc = torch.empty(B, device=dev).uniform_(*self.scale)
        ang = torch.where(on, ang, torch.zeros_like(ang))
        sc = torch.where(on, sc, torch.ones_like(sc))
        fx = 1.0 - 2.0 * (torch.rand(B, device=dev) < self.p_flip).float()
        fy = 1.0 - 2.0 * (torch.rand(B, device=dev) < self.p_flip).float()
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 1] = cos * fx, -sin * fy
        theta[:, 1, 0], theta[:, 1, 1] = sin * fx, cos * fy
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                          align_corners=False)[:, 0].long()

        def u(lo, hi):
            return torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)

        def m(p):
            return (torch.rand(B, 1, 1, 1, device=dev) < p).float()

        mc = m(self.p_contrast)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = mc * ((x - mean) * u(0.75, 1.25) + mean) + (1 - mc) * x
        x = x + m(self.p_brightness) * u(-0.1, 0.1)
        x = x.clamp(0.0, 1.0)
        mg = m(self.p_gamma)
        x = mg * x.pow(u(0.7, 1.5)) + (1 - mg) * x
        x = x + m(self.p_noise) * torch.randn_like(x) * u(0.0, 0.03)
        return x, y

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
