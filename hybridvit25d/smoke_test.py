"""
Run this FIRST on Kaggle (takes ~1 minute, no dataset needed):
    python smoke_test.py
Checks shapes, parameter registration, loss finiteness/backward, the LR schedule,
the GPU augmenter, the data sampler (on a fake cache), sliding-window inference
and the metrics against analytic values.
"""
import json
import os
import tempfile

import numpy as np
import torch

from config import Config, get_config
from dataset import GPUAugmenter, LiTS25DTrainDataset
from inference import fuse_cascade, postprocess, predict_volume
from losses import build_loss
from preprocess import roi_bbox_3d
from metrics import hd95_assd, lesion_detection, structure_metrics
from model import build_model, count_params
from train import EarlyStopping, WarmupCosineRestarts

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = Config(pretrained_encoder=False, batch_size=4, patch_size=256, iters_per_epoch=2, num_workers=0)

# 1) model: train (deep supervision) and eval outputs, ablation variants
for use_vit, gates in [(True, True), (False, False)]:
    cfg.use_vit, cfg.use_attention_gates = use_vit, gates
    m = build_model(cfg).to(dev)
    x = torch.randn(2, cfg.in_channels, 256, 256, device=dev)
    m.train()
    outs = m(x)
    assert [o.shape[-1] for o in outs] == [256, 128, 64, 32], [o.shape for o in outs]
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, cfg.in_channels, 320, 448, device=dev)).shape == (1, 3, 320, 448)
    print(f"model vit={use_vit} gates={gates}: {count_params(m) / 1e6:.2f} M params OK")
cfg.use_vit, cfg.use_attention_gates = True, True
model = build_model(cfg).to(dev)
assert sum(p.numel() for p in model.bottleneck.parameters()) > 0

# 2) loss + backward
loss_fn = build_loss(cfg).to(dev)
model.train()
y = torch.zeros(2, 256, 256, dtype=torch.long, device=dev)
y[:, 60:180, 60:180] = 1
y[:, 100:120, 100:120] = 2
loss = loss_fn(model(torch.randn(2, cfg.in_channels, 256, 256, device=dev)), y)
loss.backward()
assert torch.isfinite(loss)
assert model.bottleneck.proj_out.weight.grad is not None
print(f"loss OK: {loss.item():.4f}")

# 3) LR schedule and early stopping
s = WarmupCosineRestarts(3e-4, 1e-6, 4, 32, 2, 0.7)
print("lr @ epochs 0,4,20,35.9,36,68,99.99:",
      [f"{s.lr(t):.2e}" for t in [0, 4, 20, 35.9, 36, 68, 99.99]])
assert s.lr(99.99) < 1e-5 and s.lr(36) > s.lr(35.9)
es = EarlyStopping(3, 1e-3, 0.5)
for ep, sc in enumerate([0.5, 0.6, 0.6, 0.6, 0.6, 0.6]):
    _, stop = es.step(sc, ep, 0, 0.9)
assert stop and es.best_epoch == 1
print("scheduler / early stopping OK")

# 4) GPU augmenter keeps labels valid
xa, ya = GPUAugmenter(p_spatial=1.0)(torch.rand(4, 5, 64, 64, device=dev), torch.randint(0, 3, (4, 64, 64), device=dev))
assert xa.shape == (4, 5, 64, 64) and set(ya.unique().tolist()) <= {0, 1, 2}
print("augmenter OK")

# 5) sampler on a fake cache
with tempfile.TemporaryDirectory() as d:
    vol = np.random.randint(0, 255, (30, 200, 220), dtype=np.uint8)
    seg = np.zeros_like(vol)
    seg[5:25, 50:150, 50:150] = 1
    seg[10:15, 90:100, 90:100] = 2
    np.save(os.path.join(d, "7_img.npy"), vol)
    np.save(os.path.join(d, "7_seg.npy"), seg)
    np.savez(os.path.join(d, "7_fg.npz"), liver=np.argwhere(seg > 0), tumor=np.argwhere(seg == 2))
    json.dump({"7": {}}, open(os.path.join(d, "index.json"), "w"))
    ds = LiTS25DTrainDataset(d, [7], cfg)
    xs, ys = ds[0]
    assert xs.shape == (5, 256, 256) and ys.shape == (256, 256)
    hits = sum(int((ds[i][1] == 2).any()) for i in range(40))
    print(f"sampler OK (tumour present in {hits}/40 patches, expected ~50 %+)")

    # 6) sliding-window inference on a non-square volume smaller and larger than the patch
    model.eval()
    probs = predict_volume(model, vol[:6], cfg, dev, tta=True)
    assert probs.shape == (3, 6, 200, 220) and np.allclose(probs.astype(np.float32).sum(0), 1, atol=1e-2)
    labs = predict_volume(model, np.random.randint(0, 255, (3, 300, 400), dtype=np.uint8), cfg, dev, as_labels=True)
    assert labs.shape == (3, 300, 400)
    print("inference OK")

# 7) metrics vs analytic values
g = np.zeros((40, 80, 80), bool)
g[10:30, 20:60, 20:60] = True
p = np.zeros_like(g)
p[10:30, 24:64, 20:60] = True                      # 4-voxel shift along y
sp = (2.0, 1.0, 1.0)
r = structure_metrics(p, g, sp)
assert abs(r["dice"] - 0.9) < 1e-9, r["dice"]
hd, _ = hd95_assd(p, g, sp)
assert 3.0 <= hd <= 4.0 + 1e-6, hd
assert structure_metrics(np.zeros_like(g), np.zeros_like(g), sp)["dice"] == 1.0
assert np.isnan(structure_metrics(p, np.zeros_like(g), sp)["hd95"])
les = lesion_detection(p, g)
assert les["n_lesions"] == 1 and les["n_detected"] == 1
lab = np.zeros((10, 50, 50), np.uint8)
lab[2:8, 10:40, 10:40] = 1
lab[0, 0, 0] = 2
assert postprocess(lab)[0, 0, 0] == 0
print(f"metrics OK (Dice {r['dice']:.3f}, HD95 {hd:.2f} mm)")
# 8) stage 2 (binary tumour model) + cascade fusion
c2 = get_config(["--stage", "tumor", "--pretrained_encoder", "false"])
assert c2.num_classes == 2 and c2.dice_class_weights == (1.0,)
m2 = build_model(c2).to(dev).train()
y2 = torch.zeros(2, 256, 256, dtype=torch.long, device=dev)
y2[:, 100:120, 100:120] = 1
l2 = build_loss(c2).to(dev)(m2(torch.randn(2, c2.in_channels, 256, 256, device=dev)), y2)
l2.backward()
assert torch.isfinite(l2)
s1 = np.zeros((20, 60, 60), np.uint8)
s1[5:15, 10:40, 10:40] = 1
s1[8, 20, 20] = 2
box = roi_bbox_3d(s1 > 0, (2.0, 1.0, 1.0), 4.0)
t = np.zeros((box[1] - box[0], box[3] - box[2], box[5] - box[4]), bool)
t[6 - box[0], 25 - box[2], 25 - box[4]] = True           # inside the liver -> kept
t[0, 0, 0] = True                                        # far outside -> removed
fused = fuse_cascade(s1, t, box, 2)
assert fused[6, 25, 25] == 2 and fused[box[0], box[2], box[4]] == 0 and fused[8, 20, 20] == 1
print(f"stage 2 + cascade fusion OK (loss {l2.item():.4f})")
print("\nALL SMOKE TESTS PASSED")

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
