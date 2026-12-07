"""
Central configuration for the HybridViT-2.5D LiTS pipeline.

Every field can be overridden from the command line, e.g.
    python train.py --fold 2 --batch_size 12 --use_vit false
"""
import argparse
import json
import os
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # ---------------- paths ----------------
    raw_root: str = "/kaggle/input"            # searched recursively for volume-*.nii / segmentation-*.nii
    prep_dir: str = "/kaggle/working/prep"     # preprocessed cache (persist it as a Kaggle Dataset)
    out_dir: str = "/kaggle/working/runs"
    run_name: str = "hybridvit25d"
    stage: str = "liver"                       # "liver": stage 1 (bg/liver/tumour, whole abdomen)
                                               # "tumor": stage 2 (bg/tumour inside the liver ROI)
    resume_from: str = ""                      # attached previous Output, e.g. /kaggle/input/<nb>/runs

    # ---------------- split (identical rule to the existing nnU-Net notebook) ----------------
    split_seed: int = 42
    test_fraction: float = 0.20
    bad_train_cases: tuple = (48, 50, 51)
    n_folds: int = 5
    fold: int = 0
    train_folds: str = ""                      # e.g. "0,1" to train several folds in one session

    # ---------------- preprocessing ----------------
    hu_min: float = -200.0
    hu_max: float = 250.0
    spacing_z: float = 1.5                     # mm, target slice spacing (makes 2.5D context physically consistent)
    spacing_xy: float = 0.8                    # mm, target in-plane spacing
    train_z_margin: int = 8                    # slices kept above/below the liver for training cases

    # ---------------- 2.5D input ----------------
    n_context: int = 2                         # neighbours per side -> 2*2+1 = 5 input channels

    # ---------------- sampling / loader ----------------
    patch_size: int = 256
    batch_size: int = 16
    iters_per_epoch: int = 250
    p_tumor: float = 0.5                       # fraction of patches centred on tumour voxels
    p_liver: float = 0.3                       # fraction centred on liver voxels (rest: random)
    num_workers: int = 4

    # ---------------- model ----------------
    use_vit: bool = True
    use_attention_gates: bool = True
    vit_dim: int = 256
    vit_layers: int = 4
    vit_heads: int = 8
    vit_dropout: float = 0.1
    pretrained_encoder: bool = True            # ImageNet ResNet-34 (needs Internet ON the first time)
    deep_supervision: bool = True
    num_classes: int = 3                       # background, liver, tumour

    # ---------------- optimisation ----------------
    max_epochs: int = 100
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-2
    warmup_epochs: int = 4
    restart_t0: int = 32                       # 4 warm-up + 32 + 64 = 100 -> last cycle ends exactly at epoch 100
    restart_tmult: int = 2
    restart_decay: float = 0.7                 # peak LR multiplier per restart
    grad_clip: float = 1.0
    amp: bool = True
    channels_last: bool = True
    seed: int = 1234

    # ---------------- loss ----------------
    w_dice: float = 1.0
    w_focal: float = 1.0
    tversky_alpha: float = 0.3                 # alpha = beta = 0.5 gives plain soft Dice (use for the ablation)
    tversky_beta: float = 0.7                  # beta > alpha penalises false negatives -> higher recall
    focal_gamma: float = 2.0
    focal_class_weights: tuple = (1.0, 1.0, 3.0)
    dice_class_weights: tuple = (1.0, 2.0)     # liver, tumour

    # ---------------- validation / early stopping ----------------
    val_every: int = 1
    val_liver_weight: float = 0.3              # score = 0.3 * liver Dice + 0.7 * tumour Dice
    es_patience: int = 15
    es_min_delta: float = 1e-3
    es_low_lr_frac: float = 0.5                # patience only counts in the low-LR half of each cosine cycle

    # ---------------- Kaggle budget ----------------
    time_budget_h: float = 11.0                # graceful stop + resumable checkpoint before the 12 h kill

    # ---------------- inference / evaluation ----------------
    sw_overlap: float = 0.5
    sw_batch: int = 32
    tta_flip: bool = True
    postprocess: bool = True
    eval_split: str = "test"                   # "test" or "val"
    eval_folds: str = ""                       # "" -> current fold only; "0,1,2,3,4" -> fold ensemble
    save_pred_nifti: bool = False

    # ---------------- cascade (stage 2) ----------------
    roi_margin_mm: float = 15.0                # margin around the liver bounding box
    cascade_run_name: str = ""                 # stage-2 run to combine with this stage-1 run in evaluate.py
    cascade_folds: str = ""                    # "" -> same folds as eval_folds
    cascade_dilate_vox: int = 3                # stage-2 tumour must lie inside the dilated stage-1 liver

    @property
    def in_channels(self) -> int:
        return 2 * self.n_context + 1


# Stage-2 defaults: finer grid, liver-focused HU window, binary output, ROI-heavy sampling.
# Applied BEFORE command-line parsing, so any explicit flag still overrides them.
STAGE_PRESETS = {
    "liver": {},
    "tumor": dict(run_name="cascade_tumor", prep_dir="/kaggle/working/prep_tumor",
                  num_classes=2, spacing_z=1.0, spacing_xy=0.7, hu_min=-100.0, hu_max=200.0,
                  dice_class_weights=(1.0,), focal_class_weights=(1.0, 3.0),
                  p_tumor=0.5, p_liver=0.4),
}


def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y", "t")


def get_config(argv=None) -> Config:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--stage", default="liver", choices=list(STAGE_PRESETS))
    stage = pre.parse_known_args(argv)[0].stage
    preset = STAGE_PRESETS[stage]

    parser = argparse.ArgumentParser(description="HybridViT-2.5D LiTS pipeline")
    for f in fields(Config):
        default = preset.get(f.name, f.default)
        flag = "--" + f.name
        if isinstance(default, bool):
            parser.add_argument(flag, type=_str2bool, default=default)
        elif isinstance(default, tuple):
            elem_type = type(default[0]) if default else float
            parser.add_argument(flag, type=elem_type, nargs="+", default=list(default))
        else:
            parser.add_argument(flag, type=type(default), default=default)
    # parse_known_args: tolerate Jupyter's own "-f kernel.json" argument
    args, _ = parser.parse_known_args(argv)
    values = vars(args)
    for f in fields(Config):
        if isinstance(f.default, tuple):
            values[f.name] = tuple(values[f.name])
    return Config(**values)


def parse_fold_list(text: str, fallback: int):
    text = (text or "").strip()
    if not text:
        return [fallback]
    return [int(t) for t in text.replace(" ", "").split(",") if t != ""]


def fold_dir(cfg: Config, fold: int) -> str:
    return os.path.join(cfg.out_dir, cfg.run_name, f"fold_{fold}")


def save_config(cfg: Config, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)


def config_from_dict(d: dict) -> Config:
    valid = {f.name: f for f in fields(Config)}
    clean = {}
    for k, v in d.items():
        if k in valid:
            clean[k] = tuple(v) if isinstance(valid[k].default, tuple) else v
    return Config(**clean)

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
