# HybridViT-2.5D pipeline (source recovered from the Kaggle run output)

These are the exact files the 2.5D stage-1 and stage-2 training and evaluation ran on Kaggle, recovered from the saved output of the private notebook `ibrahim71119/notebookb5bfea3fe3` (version 12 of 12).

- `config.py` central configuration, every field overridable from the command line (`--use_vit false`, `--use_attention_gates false` are the ablation switches)
- `preprocess.py` resampling, HU window, 2.5D patch extraction, case discovery and the case split
- `dataset.py` training and validation loaders
- `model.py` ResNet-34 encoder, Transformer bottleneck, attention-gated decoder (`HybridViT25D`)
- `losses.py` Tversky-Dice plus focal, deep supervision
- `metrics.py` Dice, lesion-level detection, false-positive components, HD95
- `train.py` training loop, warm-up plus cosine restarts, early stopping on 0.3 liver + 0.7 tumor Dice
- `evaluate.py` test-set and out-of-fold evaluation (the script behind every table in the paper)
- `inference.py` sliding-window inference with flip TTA
- `smoke_test.py` one-batch sanity check

Stage 2 (the liver-restricted tumor cascade) uses the same code with `--stage tumor` and `--run_name cascade_tumor`.

Nothing here has been modified. The files are the pipeline as it ran, not a cleaned-up release.
