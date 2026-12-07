"""
HybridViT-2.5D: ResNet-34 CNN encoder (local texture) + Transformer bottleneck
(global liver/lesion context) + attention-gated U-Net decoder with a full-
resolution skip (small-lesion recall) and deep supervision.

Encoder strides: /2 (64) /4 (64) /8 (128) /16 (256). ResNet layer4 is dropped,
as in TransUNet: the Transformer at 1/16 resolution gives global context with
256 tokens per 256x256 patch, which is cheap on a T4.
Ablation switches: use_vit, use_attention_gates (for the paper's ablation table).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018); gate and skip share spatial size."""

    def __init__(self, skip_ch, gate_ch, inter_ch):
        super().__init__()
        self.wx = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wg = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Conv2d(inter_ch, 1, 1)
        nn.init.constant_(self.psi.bias, 2.0)   # start ~open (sigmoid(2)=0.88): no early gradient starvation

    def forward(self, skip, gate):
        a = torch.sigmoid(self.psi(F.relu(self.wx(skip) + self.wg(gate), inplace=True)))
        return skip * a


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_gate):
        super().__init__()
        self.reduce = ConvBNAct(in_ch, out_ch, k=1)
        self.gate = AttentionGate(skip_ch, out_ch, max(skip_ch // 2, 16)) if use_gate else None
        self.fuse = nn.Sequential(ConvBNAct(out_ch + skip_ch, out_ch), ConvBNAct(out_ch, out_ch))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        if self.gate is not None:
            skip = self.gate(skip, x)
        return self.fuse(torch.cat([x, skip], dim=1))


class ViTBottleneck(nn.Module):
    """Pre-norm Transformer over the 1/16 feature map with an interpolatable 2D
    positional embedding (train on 256 patches, infer on any size). The output
    projection is zero-initialised, so the block starts as an identity mapping
    (stable early training; no NaN warm-up issues)."""

    def __init__(self, channels, dim, depth, heads, dropout, base_grid):
        super().__init__()
        self.proj_in = nn.Conv2d(channels, dim, 1)
        self.pos = nn.Parameter(torch.zeros(1, dim, base_grid, base_grid))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Conv2d(dim, channels, 1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.proj_in(x)
        pos = self.pos
        if pos.shape[-2:] != (H, W):
            pos = F.interpolate(pos, size=(H, W), mode="bicubic", align_corners=False)
        t = (t + pos).flatten(2).transpose(1, 2)
        t = self.norm(self.encoder(t))
        t = t.transpose(1, 2).reshape(B, -1, H, W)
        return x + self.proj_out(t)


def _resnet34(pretrained):
    import torchvision
    if pretrained:
        try:
            return torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        except Exception as exc:  # no Internet in the session
            print(f"[model] WARNING: could not load ImageNet weights ({exc}); training from scratch")
    return torchvision.models.resnet34(weights=None)


class HybridViT25D(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        in_ch, nc = cfg.in_channels, cfg.num_classes
        r = _resnet34(cfg.pretrained_encoder)
        conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():   # inflate RGB filters to 2k+1 slices, preserving activation scale
            conv1.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * (3.0 / in_ch))
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)          # /2, 64
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3 = r.layer1, r.layer2, r.layer3   # /4 64, /8 128, /16 256
        self.full_res = nn.Sequential(ConvBNAct(in_ch, 32), ConvBNAct(32, 32))   # /1 skip
        self.bottleneck = (ViTBottleneck(256, cfg.vit_dim, cfg.vit_layers, cfg.vit_heads,
                                         cfg.vit_dropout, cfg.patch_size // 16)
                           if cfg.use_vit else nn.Identity())
        g = cfg.use_attention_gates
        self.dec3 = DecoderBlock(256, 128, 128, g)   # /8
        self.dec2 = DecoderBlock(128, 64, 64, g)     # /4
        self.dec1 = DecoderBlock(64, 64, 48, g)      # /2
        self.dec0 = DecoderBlock(48, 32, 32, g)      # /1
        self.head = nn.Conv2d(32, nc, 1)
        self.ds_heads = (nn.ModuleList([nn.Conv2d(48, nc, 1), nn.Conv2d(64, nc, 1), nn.Conv2d(128, nc, 1)])
                         if cfg.deep_supervision else None)

    def forward(self, x):
        f0 = self.full_res(x)
        f1 = self.stem(x)
        f2 = self.enc1(self.pool(f1))
        f3 = self.enc2(f2)
        f4 = self.bottleneck(self.enc3(f3))
        d3 = self.dec3(f4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)
        d0 = self.dec0(d1, f0)
        out = self.head(d0)
        if self.training and self.ds_heads is not None:
            return [out, self.ds_heads[0](d1), self.ds_heads[1](d2), self.ds_heads[2](d3)]
        return out


def build_model(cfg: Config) -> nn.Module:
    return HybridViT25D(cfg)


def param_groups(model, weight_decay):
    """No weight decay on biases, norm parameters and the positional embedding."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".pos") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def count_params(model):
    return sum(p.numel() for p in model.parameters())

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
