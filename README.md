# 2.5D ResNet-34 / Transformer cascade for liver tumor segmentation (code)

Code for the 2.5D ResNet-34 + Transformer two-stage cascade compared with an nnU-Net configuration on LiTS, as described in the accompanying manuscript (under review preparation; no journal decision yet).

## What is in this repository

- `hybridvit25d/`: training, inference and evaluation code for the stage-1 (liver and tumor) and stage-2 (tumor inside the liver region of interest) networks, as it ran on Kaggle.
- `scripts/paired_stats.py`: paired bootstrap confidence interval and Wilcoxon test for two per-case result tables with matching case ids.

## What is not included

- No datasets. LiTS and MSD Task 08 are public and must be obtained from their own sources, under their own terms. No CT images, labels or model weights are included.
- No case-level results, case-split files or per-case metric tables. These are available from the corresponding author on request.
- The nnU-Net custom trainer and the lesion-level evaluation script are not included here.
- No pinned requirements. The code uses PyTorch, torchvision, NumPy, SciPy, pandas and nibabel; versions were not recorded.

## Status

The files in `hybridvit25d/` were recovered from the saved output of a Kaggle notebook. They compile, but they were not re-run end to end after recovery, so treat them as the pipeline as it ran, not as a tested release.

## License

The code in this repository is released under the MIT License (see `LICENSE`), copyright the author named there. The license covers only the code in this repository. It does not cover any dataset, image, label or result file, none of which are distributed here. Third-party libraries keep their own licenses (PyTorch and torchvision: BSD-3-Clause; NumPy, SciPy, pandas, nibabel: BSD-style). The ResNet-34 encoder uses torchvision's ImageNet-pretrained weights, which are downloaded by torchvision and are not part of this repository. The file headers carry no third-party copyright notices, and the authors are not aware of third-party source copied into these files.
