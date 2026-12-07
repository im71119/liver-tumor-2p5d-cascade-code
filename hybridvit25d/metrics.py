"""
Evaluation metrics (numpy / scipy only; run on CPU on the ORIGINAL voxel grid).

Per case and structure: Dice, IoU, Precision, Recall (sensitivity), HD95, ASSD
(in mm, anisotropic spacing), plus TP/FP/FN for LiTS-style global Dice.
Lesion-wise detection: per-lesion sensitivity and false-positive components.

Empty-mask convention (kept identical to the existing notebook so numbers stay
comparable): both empty -> Dice 1, HD95 0; exactly one empty -> Dice 0, HD95 NaN.
The flags gt_empty / pred_empty are stored so tumour metrics can also be
reported on tumour-positive cases only (recommended in the paper).

HD95 = 95th percentile of the POOLED symmetric surface distances (medpy-style,
same as the notebook). method="max_directed" gives the MONAI-style variant.
"""
import numpy as np
from scipy import ndimage

_STRUCT_CACHE = {}


def _struct(ndim):
    if ndim not in _STRUCT_CACHE:
        _STRUCT_CACHE[ndim] = ndimage.generate_binary_structure(ndim, 1)
    return _STRUCT_CACHE[ndim]


def _surface(mask):
    return mask ^ ndimage.binary_erosion(mask, structure=_struct(mask.ndim), border_value=0)


def surface_distances(pred, gt, spacing):
    """Directed surface distances pred->gt and gt->pred (mm), computed inside the
    bounding box of pred|gt (exact, because every surface voxel lies inside it)."""
    union = pred | gt
    bbox = ndimage.find_objects(union.astype(np.uint8))[0]
    bbox = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(bbox, union.shape))
    p, g = pred[bbox], gt[bbox]
    sp, sg = _surface(p), _surface(g)
    dt_to_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_to_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dt_to_g[sp], dt_to_p[sg]


def hd95_assd(pred, gt, spacing, method="pooled"):
    d_pg, d_gp = surface_distances(pred, gt, spacing)
    pooled = np.concatenate([d_pg, d_gp])
    if method == "max_directed":
        hd = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    else:
        hd = np.percentile(pooled, 95)
    return float(hd), float(pooled.mean())


def structure_metrics(pred, gt, spacing, surface=True, hd_method="pooled"):
    pred, gt = pred.astype(bool, copy=False), gt.astype(bool, copy=False)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    p_empty, g_empty = tp + fp == 0, tp + fn == 0
    res = dict(tp=tp, fp=fp, fn=fn, gt_empty=g_empty, pred_empty=p_empty,
               gt_volume_ml=(tp + fn) * float(np.prod(spacing)) / 1000.0)
    if p_empty and g_empty:
        res.update(dice=1.0, iou=1.0, precision=1.0, recall=1.0, hd95=0.0, assd=0.0)
        return res
    if p_empty or g_empty:
        res.update(dice=0.0, iou=0.0, precision=0.0, recall=0.0, hd95=float("nan"), assd=float("nan"))
        return res
    res.update(dice=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn),
               precision=tp / (tp + fp), recall=tp / (tp + fn))
    if surface:
        res["hd95"], res["assd"] = hd95_assd(pred, gt, spacing, hd_method)
    else:
        res["hd95"], res["assd"] = float("nan"), float("nan")
    return res


def lesion_detection(pred, gt, min_overlap_vox=1):
    """Lesion-wise sensitivity: a GT lesion (26-connected component) counts as
    detected if it overlaps the prediction by >= min_overlap_vox voxels."""
    pred, gt = pred.astype(bool, copy=False), gt.astype(bool, copy=False)
    full = ndimage.generate_binary_structure(3, 3)
    gl, ng = ndimage.label(gt, structure=full)
    pl, npred = ndimage.label(pred, structure=full)
    detected = 0
    if ng:
        overlap = np.bincount(gl[pred].ravel(), minlength=ng + 1)[1:]
        detected = int((overlap >= min_overlap_vox).sum())
    fp_comp = 0
    if npred:
        hit = np.bincount(pl[gt].ravel(), minlength=npred + 1)[1:]
        fp_comp = int((hit == 0).sum())
    return dict(n_lesions=int(ng), n_detected=detected, n_pred_components=int(npred), n_fp_components=fp_comp)


class GlobalAccumulator:
    """LiTS 'Dice global': TP/FP/FN summed over all cases before computing Dice."""

    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def add(self, m):
        self.tp += m["tp"]
        self.fp += m["fp"]
        self.fn += m["fn"]

    def summary(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        return dict(dice_global=2 * tp / max(2 * tp + fp + fn, 1),
                    recall_global=tp / max(tp + fn, 1),
                    precision_global=tp / max(tp + fp, 1))


def dice_from_masks(pred, gt):
    """Fast Dice (no surface distances) used for per-epoch validation."""
    tp = np.count_nonzero(pred & gt)
    s = np.count_nonzero(pred) + np.count_nonzero(gt)
    return 1.0 if s == 0 else 2.0 * tp / s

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
