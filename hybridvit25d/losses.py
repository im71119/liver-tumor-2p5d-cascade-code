"""
Hybrid loss for severe class imbalance (tumour is ~0.1 % of CT voxels).

L = w_dice * Tversky-Dice (batch-level, foreground classes)
  + w_focal * class-weighted Focal loss

* Region term: batch-level soft Tversky. With alpha = beta = 0.5 it IS the soft
  Dice loss; with alpha = 0.3 / beta = 0.7 false negatives cost more than false
  positives, which directly raises recall on small lesions. Batch-level sums
  (not per-slice) keep the term stable on slices without tumour.
* Voxel term: Focal loss (gamma = 2) down-weights the millions of easy
  background voxels, with an extra class weight on tumour.
* Deep supervision: the same loss on /2, /4, /8 decoder outputs with weights
  1, 1/2, 1/4, 1/8 (normalised).
All terms are computed in float32 even under AMP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class TverskyDiceLoss(nn.Module):
    def __init__(self, num_classes, alpha=0.3, beta=0.7, fg_weights=(1.0, 2.0), smooth=1.0):
        super().__init__()
        self.nc, self.alpha, self.beta, self.smooth = num_classes, alpha, beta, smooth
        w = torch.tensor(fg_weights, dtype=torch.float32)
        assert len(w) == num_classes - 1, "dice_class_weights needs one weight per foreground class"
        self.register_buffer("w", w / w.sum())

    def forward(self, logits, target):
        probs = logits.float().softmax(dim=1)
        onehot = F.one_hot(target, self.nc).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        tp = (probs * onehot).sum(dims)
        fp = (probs * (1.0 - onehot)).sum(dims)
        fn = ((1.0 - probs) * onehot).sum(dims)
        ti = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return ((1.0 - ti[1:]) * self.w).sum()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, class_weights=(1.0, 1.0, 3.0)):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = logpt.exp()
        w = self.cw[target]
        loss = -w * (1.0 - pt).pow(self.gamma) * logpt
        return loss.sum() / w.sum().clamp_min(1.0)


class DiceFocalLoss(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w_dice, self.w_focal = cfg.w_dice, cfg.w_focal
        self.dice = TverskyDiceLoss(cfg.num_classes, cfg.tversky_alpha, cfg.tversky_beta, cfg.dice_class_weights)
        self.focal = FocalLoss(cfg.focal_gamma, cfg.focal_class_weights)

    def forward(self, logits, target):
        return self.w_dice * self.dice(logits, target) + self.w_focal * self.focal(logits, target)


class DeepSupervisionLoss(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, outputs, target):
        if torch.is_tensor(outputs):
            return self.base(outputs, target)
        weights = torch.tensor([1.0 / 2 ** i for i in range(len(outputs))])
        weights = weights / weights.sum()
        total = 0.0
        for w, out in zip(weights.tolist(), outputs):
            if out.shape[-2:] != target.shape[-2:]:
                t = F.interpolate(target[:, None].float(), size=out.shape[-2:], mode="nearest-exact")[:, 0].long()
            else:
                t = target
            total = total + w * self.base(out, t)
        return total


def build_loss(cfg: Config) -> nn.Module:
    return DeepSupervisionLoss(DiceFocalLoss(cfg))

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
