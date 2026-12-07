# 2.5D ResNet-34 / Transformer cascade for liver tumor segmentation (code)

Code for the 2.5D ResNet-34 + Transformer two-stage cascade compared with an nnU-Net configuration on LiTS, as described in the accompanying manuscript (under review preparation; no journal decision yet).

## What is in this repository

- `hybridvit25d/`: training, inference and evaluation code for the stage-1 (liver and tumor) and stage-2 (tumor inside the liver region of interest) networks, as it ran on Kaggle.
- `hybridvit25d/metrics.py`: lesion-level scoring. `lesion_detection` counts a ground-truth lesion as detected when the predicted tumor overlaps it by at least one voxel, and counts a predicted component with no overlap with any ground-truth tumor voxel as a false positive, both with 26-connectivity and no minimum component size, as described in Section 3.6 of the manuscript.
- `scripts/paired_stats.py`: paired bootstrap confidence interval and Wilcoxon test for two per-case result tables with matching case ids.

## What is not included

- No datasets. LiTS and MSD Task 08 are public and must be obtained from their own sources, under their own terms. No CT images, labels or model weights are included.
- No per-case result tables or case-split files in this repository. Those travel with the manuscript as supplementary material S1 to S8 (split, per-case results for every model, ablation and run records, data-quality note), and the manuscript's Data availability statement lists them.
- The nnU-Net custom trainer is not included here.
- No pinned requirements. The code uses PyTorch, torchvision, NumPy, SciPy, pandas and nibabel; versions were not recorded.

## Status

The files in `hybridvit25d/` were recovered from the saved output of a Kaggle notebook. They compile, but they were not re-run end to end after recovery, so treat them as the pipeline as it ran, not as a tested release.

## License

The code in this repository is released under the MIT License (see `LICENSE`), copyright the author named there. The license covers only the code in this repository. It does not cover any dataset, image, label or result file, none of which are distributed here. Third-party libraries keep their own licenses (PyTorch and torchvision: BSD-3-Clause; NumPy, SciPy, pandas, nibabel: BSD-style). The ResNet-34 encoder uses torchvision's ImageNet-pretrained weights, which are downloaded by torchvision and are not part of this repository. The file headers carry no third-party copyright notices, and the authors are not aware of third-party source copied into these files.
