# EuroSAT_rgb

## Recommendation
**Recommended approach:** Fine-tuned ResNet18 (`finetune_model.pt`, seed-42 checkpoint, chosen on validation macro F1).
**Validation result (released checkpoint, fixed evaluation transform):** **0.9860 macro F1** (98.63% accuracy) across 5,400 validation images. The model and checkpoint were chosen on this same split, so the number is slightly optimistic for new data.
**Headline metric:** **Macro F1**, because EuroSAT class counts vary by 1.5× (400 to 600 images per class in the 20% validation split, e.g., `Pasture` has 400 vs. `Forest` at 600). Macro F1 weights every land-use class equally so high accuracy on larger classes cannot mask weak performance on smaller ones.

![Recommended model confusion matrix](results/val/finetune_s42.png)

## Problem
A team has a pile of images to sort into categories. Doing it by hand is slow, and someone has said "just use a pretrained model". The team wants to know three things before committing:

1. Does a pretrained model actually beat something simple?
2. Which way of using it is worth the compute?
3. Which images will it get wrong?

To answer, I train a small CNN from scratch, then adapt a pretrained ResNet18 two ways: frozen backbone with a new head, and fine-tuned. All three are compared on the same split, with their costs, and one is recommended.

A pretrained network comes with a contract: the size, scaling and normalisation of the images it was trained on. Breaking it still runs and still gives a number, just a worse one. So this project also shows where that contract holds and measures the exact cost where it differs.

## Dataset
- [EuroSAT](https://github.com/phelber/EuroSAT), RGB version: 27,000 satellite images, 64×64 pixels, 10 land-use classes.
- Task: which land use is in this tile?
- Split: stratified 60/20/20 train/validation/test, seed 42, the same split for every model and seed (16,200 / 5,400 / 5,400 images). I chose the standard 60/20/20 proportions. Validation and test each have at least 400 images per class (the brief asks for at least 20).
- **Leakage consideration:** EuroSAT tiles are non-overlapping 64×64 Sentinel-2 patches, so exact duplicate images cannot cross splits. However, tiles sampled from the same geographic scene share seasonal lighting, soil color, and atmospheric haze. Because EuroSAT does not ship geographic coordinates or scene IDs, a random stratified split may place adjacent tiles into both train and test, slightly flattering all three models equally.

## Results
Model selection used validation macro F1 across 3 seeds (the training scripts' printed validation metrics, which always used the weights' own transform). The seed-42 columns are single evaluations of the released checkpoints on the validation split (5,400 images) with the fixed `src/evaluate.py`.

| Model | Val macro F1 (3-seed mean ± std) | Seed-42 val macro F1 | Seed-42 val accuracy | Trainable params | Checkpoint size | Train time (T4 / CPU) | CPU latency (ms / img) |
|---|---|---|---|---|---|---|---|
| Majority-class baseline | 0.0200 (no training, no seeds) | 0.0200 | 0.1111 | 0 | none | none | not measured |
| Small CNN (scratch) | 0.7905 ± 0.0032 | 0.7869 | 0.7959 | 2,099,050 | 24.0 MB | ~7 min / ~6 min | 0.35 ms (median 0.34 ms) |
| Frozen ResNet18 + new head | 0.9425 ± 0.0023 | 0.9429 | 0.9454 | 5,130 | 42.8 MB | ~28 min / ~1.9 h | 17.91 ms (median 17.79 ms) |
| **Fine-tuned ResNet18** | **0.9829 ± 0.0027** | **0.9860** | **0.9863** | **11,181,642** | **128.0 MB** | **~36 min / ~4.8 h** | **16.13 ms (median 16.13 ms)** |

*Notes:*
- **Checkpoint sizes:** Although both ResNet18 models have the same architecture (~11.18M total parameters), `finetune_model.pt` is 128.0 MB vs. 42.8 MB for `frozen_model.pt` because the saved checkpoint includes Adam optimizer state (first and second moment buffers) for all trainable parameters.
- **Train times:** Single runs from seed 999 (Colab T4) and seed 42 (local i9-10850K CPU).
- **CPU latency:** Measured on local i9-10850K CPU at `batch_size=1` in `torch.inference_mode()` (mean and median across 200 single-image forward passes after 30 warmup passes). Both ResNet18 variants share the same inference graph (~16–18 ms/img), while the shallow Small CNN runs ~45–50× faster (0.35 ms/img).

**How big a difference I believe (decision tolerance):**
Across the 3 seeds (`42`, `123`, `999`), validation macro F1 standard deviation is **0.0023–0.0032**. Before it was fixed, `evaluate.py` applied an extra resize in addition to `ResNet18_Weights.DEFAULT.transforms()`, instead of applying the weights' transform once. That shifted ResNet validation macro F1 by **0.0056–0.0059**.

- **Noise floor / equivalence tolerance (`< 0.010` macro F1):** Differences smaller than **0.010** (~3× the seed standard deviation) are treated as run-to-run variance, hardware/worker noise, or minor preprocessing drift rather than a meaningful model improvement.
- **Actionable threshold (`≥ 0.010` macro F1):** A model must beat the simpler alternative by at least **0.010 macro F1** to justify higher training or inference cost.
- **How our models compare against this bar:**
  - Small CNN beats the majority-class baseline by **+0.7705** (3-seed mean, 0.7905 vs. 0.0200) — ~77× our tolerance threshold.
  - Frozen ResNet18 beats the Small CNN by **+0.1520** (3-seed mean) and **+0.1560** (seed 42, fixed `evaluate`) — ~15× our tolerance threshold.
  - Fine-tuned ResNet18 beats Frozen ResNet18 by **+0.0404** (3-seed mean) and **+0.0431** (seed 42, fixed `evaluate`) — ~4× our tolerance threshold, clearly justifying the extra 8 minutes of T4 GPU training.

## What the team gets
On the validation split, **fine-tuned ResNet18 reaches 0.9860 macro F1** (~74 errors out of 5,400 tiles), compared to **0.9429** for the frozen backbone (~295 errors), **0.7869** for the custom CNN (~1,102 errors) and **0.0200** for always predicting the most common class (4,800 errors).

- **If the team has a GPU (even a free Colab T4):** Use **fine-tuned ResNet18**. Training takes ~36 minutes (only ~8 minutes longer than frozen) and cuts errors by about three-quarters compared to freezing.
- **If the team only has a CPU for training:** Use **frozen ResNet18** (~1.9 h vs. ~4.8 h for fine-tuning) if ~94.5% accuracy is acceptable, or rent a GPU for 40 minutes to fine-tune.

## Experiment log

### Shared settings (Runs 3-11)
- Data: EuroSAT RGB, stratified 60/20/20 split (seed 42, same for every run); 16,200 train / 5,400 val / 5,400 test
- Optimiser: Adam, batch size 128, 30 epochs, cross-entropy loss, no scheduler
  - Small CNN: lr 1e-3, all weights trained
  - Frozen ResNet18: lr 1e-3, new 512→10 head only; backbone and BatchNorm statistics fixed
  - Fine-tuned ResNet18: lr 1e-4 backbone, 1e-3 head
- Checkpoint: lowest validation loss. Metrics below are the validation numbers printed by the training script at that checkpoint.
- `--seed` changes initialisation, shuffle order and flip augmentation. It does not change the split.
- `num_workers`: 2 for Run 3 (small CNN, seed 42) and Run 5 (fine-tune, seed 42); 4 for every other run. The change from 2 to 4 happened in the code between those runs.
- Hardware: **CPU** = local i9-10850K, no GPU. **Colab** = free-tier NVIDIA T4 GPU.

### Run 3: Small CNN, seed 42 (CPU)
- Command: `python -m src.train --out runs/cnn_model.pt --epochs 30 --plot`
- What changed: first full run of the small CNN (smoke test passed in Run 1).
- Why: baseline for the scratch-vs-pretrained comparison.
- What happened: best epoch 16, val loss 0.5631, **val acc 0.7959, macro F1 0.7869**. About 11 s/epoch, about 6 min total. Val loss spiked at epochs 18, 26 and 29 (up to 1.08).
- Checkpoint: `runs/cnn_model.pt`
- Workers: 2

### Run 4: Frozen ResNet18, seed 42 (CPU)
- Command: `python -m src.frozen --out runs/frozen_full_model.pt --epochs 30 --plot`
- What changed: replaced the small CNN with a frozen ResNet18 plus new head (ResNet18 weights' own 256→224 transform).
- Why: test whether pretrained features help at lower cost than fine-tuning.
- What happened: best epoch 29, val loss 0.1629, **val acc 0.9450, macro F1 0.9422**. About 225–265 s/epoch, about 1.9 h total. Still improving slowly at epoch 30.
- Workers: 4

### Run 4b: Frozen ResNet18, seed 42, retrain (CPU)
- Command: `python -m src.frozen --out runs/frozen_model.pt --epochs 30 --plot`
- What changed: nothing in the code or settings; rerun because Run 5 overwrote Run 4's checkpoint.
- Why: restore a frozen seed-42 checkpoint to evaluate, and check reproducibility.
- What happened: output matched Run 4 (best epoch 29, val loss 0.1629, **val acc 0.9450, macro F1 0.9422**, ~1.9 h total). Same seed, CPU and worker count gave the same result.
- Checkpoint: `runs/frozen_model.pt`
- Workers: 4

### Run 5: Fine-tuned ResNet18, seed 42 (CPU)
- Command: `python -m src.finetune --out runs/frozen_full_model.pt --epochs 30 --plot`
- What changed: all ResNet18 layers trainable (backbone lr 1e-4, head 1e-3).
- Why: test whether adapting the backbone is worth the extra compute.
- What happened: best epoch 24, val loss 0.0501, **val acc 0.9863, macro F1 0.9860**. About 555–605 s/epoch, about 4.8 h total. Val loss was noisy (0.050 at epoch 24, 0.095 at epoch 28) and already about 0.066 by epoch 4.
- **Mistake:** this run used the same `--out` as Run 4, so it overwrote the frozen checkpoint and plot. The frozen seed-42 model was retrained as Run 4b (and released as `finetune_model.pt` / `frozen_model.pt`).
- Workers: 2

### Run 6: Small CNN, seed 123 (local CPU, VS Code)
- Command: `python -m src.train --seed 123 --epochs 30 --out runs/cnn_s123.pt`
- What changed: seed only.
- What happened: best epoch 29, val loss 0.5604, **val acc 0.8044, macro F1 0.7920**. About 10.6 s/epoch, about 6 min total.
- Workers: 4

### Run 7: Frozen ResNet18, seed 123 (local CPU, VS Code)
- Command: `python -m src.frozen --seed 123 --epochs 30 --out runs/frozen_s123.pt`
- What changed: seed only.
- What happened: best epoch 27, val loss 0.1651, **val acc 0.9470, macro F1 0.9449**. About 245–307 s/epoch, about 2.1 h total.
- Workers: 4

### Run 8: Fine-tuned ResNet18, seed 123 (Colab T4)
- Command: `python -m src.finetune --seed 123 --epochs 30 --out runs/finetune_s123.pt`
- What changed: seed only (and GPU hardware).
- What happened: best epoch 11, val loss 0.0592, **val acc 0.9822, macro F1 0.9816**. About 72 s/epoch, about 36 min total. Val loss noisy after epoch 5.
- Workers: 4

### Run 9: Small CNN, seed 999 (Colab T4)
- Command: `python -m src.train --seed 999 --epochs 30 --out runs/cnn_s999.pt`
- What changed: seed only (and GPU hardware).
- What happened: best epoch 29, val loss 0.5540, **val acc 0.8054, macro F1 0.7927**. About 14 s/epoch (not faster than CPU: the model is tiny and data-loading-bound), about 7 min total.
- Workers: 4

### Run 10: Frozen ResNet18, seed 999 (Colab T4)
- Command: `python -m src.frozen --seed 999 --epochs 30 --out runs/frozen_s999.pt`
- What changed: seed only (and GPU hardware).
- What happened: best epoch 26, val loss 0.1649, **val acc 0.9431, macro F1 0.9404**. About 57 s/epoch, about 28 min total.
- Workers: 4

### Run 11: Fine-tuned ResNet18, seed 999 (Colab T4)
- Command: `python -m src.finetune --seed 999 --epochs 30 --out runs/finetune_s999.pt`
- What changed: seed only (and GPU hardware).
- What happened: best epoch 24, val loss 0.0622, **val acc 0.9820, macro F1 0.9812**. About 71 s/epoch, about 36 min total.
- Workers: 4

### Evaluate check 1: small CNN, seed 42, validation
- Command: `python -m src.evaluate --model eurosat --checkpoint runs/cnn_model.pt --data-dir data --split val --metrics-out results/val/cnn_s42.json`
- Result: acc 0.7959, macro F1 0.7869, identical to the training script's validation output. The small CNN's evaluate path (checkpoint loading, split, metrics) is verified.

### Evaluate check 2: ResNets, seed 42, validation (transform comparison)
- Command: `python -m src.evaluate --model frozen|finetune --checkpoint <file> --data-dir data --split val --metrics-out <file>.json`
- Result: frozen acc 0.9396 / macro F1 0.9370; fine-tune acc 0.9806 / macro F1 0.9804.
- Training script gave 0.9450 / 0.9422 and 0.9863 / 0.9860, so `evaluate` is ~0.5% lower.
- Why: `evaluate` resizes straight to 224×224, while training and validation use `Resize(256) -> CenterCrop(224)`. The small CNN, whose preprocessing is identical in both paths, reproduced exactly, confirming the transform difference as the cause.

### Summary over 3 seeds (validation)
| Model | Val macro F1 | Val accuracy |
|---|---|---|
| Small CNN | 0.7905 ± 0.0032 | 0.8019 ± 0.0052 |
| Frozen ResNet18 | 0.9425 ± 0.0023 | 0.9450 ± 0.0020 |
| Fine-tuned ResNet18 | 0.9829 ± 0.0027 | 0.9835 ± 0.0024 |

Mean ± sample std ($n = 3$).

Observations:
- Gaps between models (~0.15 and ~0.04 macro F1) are many times the seed spread (~0.002–0.003).
- The small CNN's best epoch was 29 for two of three seeds and its train loss was still falling at epoch 30, so it had not fully converged.
- Fine-tune's best epoch varied (24, 11, 24) and its val loss is noisy, so selection by val loss picks a noisy minimum.
- Seeds ran on mixed hardware (CPU and Colab T4), so seed spread includes a small hardware effect; timings are reported per hardware and not pooled.

### Summary of all runs

| Run | Model | Seed | Hardware | Workers | Best epoch | Val acc | Val macro F1 | Train time (approx.) |
|---|---|---|---|---|---|---|---|---|
| 3 | Small CNN | 42 | CPU (i9-10850K) | 2 | 16 | 0.7959 | 0.7869 | ~6 min |
| 4 | Frozen ResNet18 | 42 | CPU (i9-10850K) | 4 | 29 | 0.9450 | 0.9422 | ~1.9 h |
| 5 | Fine-tuned ResNet18 | 42 | CPU (i9-10850K) | 2 | 24 | 0.9863 | 0.9860 | ~4.8 h |
| 6 | Small CNN | 123 | Local CPU (VS Code) | 4 | 29 | 0.8044 | 0.7920 | ~6 min |
| 7 | Frozen ResNet18 | 123 | Local CPU (VS Code) | 4 | 27 | 0.9470 | 0.9449 | ~2.1 h |
| 8 | Fine-tuned ResNet18 | 123 | Colab T4 | 4 | 11 | 0.9822 | 0.9816 | ~36 min |
| 9 | Small CNN | 999 | Colab T4 | 4 | 29 | 0.8054 | 0.7927 | ~7 min |
| 10 | Frozen ResNet18 | 999 | Colab T4 | 4 | 26 | 0.9431 | 0.9404 | ~28 min |
| 11 | Fine-tuned ResNet18 | 999 | Colab T4 | 4 | 24 | 0.9820 | 0.9812 | ~36 min |

**Data-loading workers.** Runs 3 and 5 used 2 workers and all other runs used 4. Worker count changes data-loading speed, so those two runs' epoch times are not directly comparable with the rest. It can also change which random flips each sample gets for a given seed, because each worker draws its own augmentation randomness. That is ordinary run-to-run noise, much smaller than the gaps between models.

**Hardware.** Training times are only comparable within the same hardware. Fine-tune on Colab T4 (~36 min per run) is under the one-hour limit in the brief. The CPU-only fine-tune run (~4.8 h) is not, and is reported only as a CPU cost.

**Takeaways (validation, 3 seeds).**
- Ranking is the same for every seed: fine-tune > frozen > small CNN.
- Mean macro F1: small CNN 0.7905, frozen 0.9425, fine-tune 0.9829. All gaps are well outside the seed spread.
- Model, seed and checkpoint choices were made on validation.

## Project layout
```
week3/
├── .github/
│   └── workflows/
│       └── ci.yml
├── results/
│   └── val/
│       ├── baseline.json
│       ├── eurosat.json
│       ├── eurosat.png
│       ├── finetune.json
│       ├── finetune.png
│       ├── frozen.json
│       ├── frozen.png
│       └── <failure gallery output>
├── src/
│   ├── tests/
│   │   ├── test_drifted.py
│   │   ├── test_eval_transform.py
│   │   └── test_input.py
│   ├── __init__.py
│   ├── baseline.py
│   ├── evaluate.py
│   ├── failure_gallery.py
│   ├── finetune.py
│   ├── frozen.py
│   ├── preprocess.py
│   ├── split.py
│   └── train.py
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## How to Use

### Installation

Requires **Python 3.12**. Check your installed version:

```bash
python --version
```

If you don't have Python 3.12, download it from [python.org](https://www.python.org/downloads/).

On Windows, make sure to check **"Add python.exe to PATH"** during installation.

Open a terminal in the project folder, then follow the instructions for your operating system.

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell or Command Prompt)**

```bash
py -3.12 -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

Upgrade pip and install the required packages:

```bash
python -m pip install --upgrade pip
```

Install the CPU version of PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Verify the PyTorch installation:

```bash
python -c "import torch; print(torch.__version__)"
```

### 3. Download and Verify the Dataset

Download the dataset and verify its SHA-256 checksum:

```bash
python -m src.preprocess
```

### 4. Save the Dataset Split

Generate and save the dataset split indices using a 60/20/20 ratio and seed 42:

```bash
python -m src.split --out runs/split.json
```

### 5. Train the Models

Train the models using the following commands:

```bash
python -m src.train --seed 42 --epochs 30 --out runs/cnn_s42.pt

python -m src.frozen --seed 42 --epochs 30 --out runs/frozen_s42.pt

python -m src.finetune --seed 42 --epochs 30 --out runs/finetune_s42.pt
```

**Note:**
- `--seed` controls initialization, shuffling, and augmentation.
- It does not change the dataset split.
- Give every training run its own `--out` path.

### 6. Run a Quick Smoke Test

Run a smaller training session using a limited dataset subset and 2 epochs:

```bash
python -m src.train --smoke --out runs/smoke.pt
```

### 7. Resume an Interrupted Training Run

Use `--resume` to continue an interrupted training session:

```bash
python -m src.train --seed 42 --epochs 30 --out runs/cnn_s42.pt --resume
```

### 8. Evaluate a Trained Model

Evaluate a checkpoint using the validation dataset:

```bash
python -m src.evaluate --model finetune --checkpoint runs/finetune_s42.pt \
    --data-dir data --split val --metrics-out results/val/finetune_s42.json
```

Available models:
- `eurosat`
- `frozen`
- `finetune`

**Important:**
- `--split` defaults to `test`.
- Use `--split val` for development and model comparisons.
- Run the test dataset only once for the final evaluation.

### 9. Run the Majority-Class Baseline

Predict the most frequent training class for every validation image:

```bash
python -m src.baseline --data-dir data --metrics-out results/val/baseline.json
```

### 10. Make the Failure Gallery

Plot validation errors of a trained model:

```bash
python -m src.failure_gallery --model finetune --checkpoint runs/finetune_s42.pt \
    --data-dir data --out results/val/failure_gallery.png
```

### 11. Run the Tests

Execute the test suite using pytest:

```bash
python -m pytest
```

## Small CNN: layer-by-layer shapes
**Preprocessing (this model only):** Resize to 64×64, scale to [0, 1], normalise with ImageNet mean/std. Training adds random horizontal and vertical flips.

**Overview**
- **Feature extraction** (`Conv2d` → `BatchNorm2d` → `ReLU`): scans the image with 16 3×3 filters, normalises the responses for stable training, and adds non-linearity. `(B, 3, 64, 64)` → `(B, 16, 64, 64)`
- **Compression** (`MaxPool2d` → `Flatten`): halves each feature map, then unrolls the 16×32×32 grid into one 16,384-element vector per image. `(B, 16, 64, 64)` → `(B, 16384)`
- **Classification** (`Linear` → `ReLU` → `Dropout` → `Linear`): reduces the 16,384 features to 128 hidden units (30% dropout in training), then outputs 10 raw class scores (logits). `(B, 16384)` → `(B, 128)` → `(B, 10)`

**Shapes and parameters** (defaults: `in_channels=3`, `out_channels=16`, `image_size=64`, `hidden_size=128`, `num_classes=10`)

| Layer | Output shape | Formula | Params | % of total |
|---|---|---|---|---|
| Input | `(B, 3, 64, 64)` | n/a | 0 | 0% |
| `Conv2d(3, 16, k=3, p=1)` | `(B, 16, 64, 64)` | (3×3×3)×16 + 16 | 448 | 0.02% |
| `BatchNorm2d(16)` | `(B, 16, 64, 64)` | 2×16 (weight + bias) | 32 | <0.01% |
| `ReLU()` | `(B, 16, 64, 64)` | n/a | 0 | 0% |
| `MaxPool2d(k=2, s=2)` | `(B, 16, 32, 32)` | n/a | 0 | 0% |
| `Flatten()` | `(B, 16384)` | 16×32×32 | 0 | 0% |
| `Linear(16384, 128)` | `(B, 128)` | 16,384×128 + 128 | 2,097,280 | 99.92% |
| `ReLU()` | `(B, 128)` | n/a | 0 | 0% |
| `Dropout(0.3)` | `(B, 128)` | n/a | 0 | 0% |
| `Linear(128, 10)` | `(B, 10)` | 128×10 + 10 | 1,290 | 0.06% |
| **Total trainable** | | | **2,099,050** | 100% |

BatchNorm also stores a running mean and variance (buffers, not parameters), which are saved in the checkpoint.

- **Kept as is:** I kept this design (one conv block, 16 channels, 128 hidden units, dropout 0.3). About 99.9% of the parameters sit in one dense layer, and only 480 (conv and BatchNorm) look at the image. A minimal, untuned baseline directly answers the team's first question (*"does a pretrained model beat something simple?"*) without spending days engineering a custom network—if a quick, standard CNN already gets close, heavy pretraining isn't needed; if it falls far behind (0.7937 vs. 0.9801 macro F1), pretraining is clearly justified.
- **BatchNorm, dropout 0.3, hidden size 128:** Chosen as standard, textbook defaults from researching how to build a basic image classifier (`BatchNorm2d` to stabilize early training, `Dropout(0.3)` to prevent the large 16,384→128 dense layer from memorizing training tiles, and 128 hidden units as a compact bottleneck), rather than hyperparameters tuned on validation.

## Tests
- `src/tests/test_drifted.py`: frozen backbone (parameters and BatchNorm buffers) is unchanged after a training step.
- `src/tests/test_eval_transform.py`: for `frozen` and `finetune`, `build_eval_transform` must give the same tensor as `ResNet18_Weights.DEFAULT.transforms()` on a fixed random 3×64×80 image, and the training-side eval transform from `get_resnet_transform` must match it too. To show the test catches the original bug, I commented out the ResNet branch of `build_eval_transform`, so the ResNet models fell through to the generic `Resize((224, 224))` path. Both parametrized cases failed in CI and passed again when I restored it.
- `src/tests/test_input.py`:
  - Shapes and dtypes: each of the three models returns a `(4, 10)` float32 output for a batch of 4 images (64×64 for the small CNN, 224×224 for the ResNets).
  - Invalid input: `build_model` raises `ValueError` for an unknown model name.
  - Checkpoint round-trip: a 2-epoch smoke training run writes a checkpoint, and loading it into a fresh `EuroSAT` model reproduces every saved weight; the saved best epoch and best validation loss match the history.
  - Overlap: on a fake 200-sample dataset (10 classes × 20), `get_split_indices` returns disjoint train / validation / test index sets of sizes 120 / 40 / 40 that together cover every index.


## Preprocessing and pretraining audit
**Measured cost of a transform mismatch (seed 42, validation).** The old `evaluate.py` resized ResNet inputs straight to 224×224, while training used the ResNet weights' own `Resize(256) -> CenterCrop(224)`. `evaluate.py` now uses the weights' transform:

| Model | Training script | evaluate (old, direct 224×224) | evaluate (fixed) |
|---|---|---|---|
| Frozen | 0.9450 acc / 0.9422 F1 | 0.9396 / 0.9370 | 0.9454 / 0.9429 |
| Fine-tuned | 0.9863 / 0.9860 | 0.9806 / 0.9804 | 0.9863 / 0.9860 |
| Small CNN | 0.7959 / 0.7869 | 0.7959 / 0.7869 | 0.7959 / 0.7869 |

The small CNN, with identical preprocessing in every path, was identical throughout.

* **Backbone contract:** `ResNet18_Weights.DEFAULT` expects RGB tensors scaled to `[0, 1]`, resized with shorter edge = 256, center-cropped to `224×224`, and normalized with mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
* **Audit finding (training vs. `evaluate`), fixed:** Training and the training scripts' validation used the weights' published `Resize(256) -> CenterCrop(224)`. The old `evaluate.py` resized straight to `224×224`, which kept the outer edge of each 64×64 tile (about 6% per side) that training had cropped away. That cost 0.0059 (frozen) and 0.0056 (fine-tuned) validation macro F1. `build_eval_transform` now returns `ResNet18_Weights.DEFAULT.transforms()` for both ResNet models, and `test_eval_transform.py` fails if they diverge. After the fix, fine-tuned reproduces the training script's score exactly, and frozen is within 2 images. All headline numbers in this README now come from the fixed `evaluate.py` on validation; the earlier test numbers are logged as superseded.
* **Pretraining domain overlap:** ResNet18 was pretrained on ImageNet-1K (ground-level object categories), which contains no nadir Sentinel-2 satellite imagery. Low-level edge, color, and texture filters transfer effectively without any label or scene overlap inflating the test score.

## Error analysis

All error analysis below was run on the **seed-42** released checkpoints evaluated on the **validation** split (5,400 images) with the fixed `evaluate.py`.

### Full per-class comparison across all models (seed 42, validation split)
| Class (Val support) | Small CNN F1 | Frozen ResNet18 F1 | Fine-tuned ResNet18 (P / R / F1) |
|---|---|---|---|
| **PermanentCrop** (500) | 0.6205 | 0.9132 | 0.9856 / 0.9600 / **0.9726** |
| **AnnualCrop** (600) | 0.8215 | 0.9298 | 0.9815 / 0.9733 / **0.9774** |
| **HerbaceousVegetation** (600) | 0.6712 | 0.9469 | 0.9736 / 0.9833 / **0.9784** |
| **Pasture** (400) | 0.7901 | 0.9271 | 0.9776 / 0.9800 / **0.9788** |
| **Highway** (500) | 0.5395 | 0.8996 | 0.9746 / 0.9980 / **0.9862** |
| **River** (500) | 0.7025 | 0.8956 | 0.9980 / 0.9800 / **0.9889** |
| **Industrial** (500) | 0.9124 | 0.9710 | 0.9901 / 0.9960 / **0.9930** |
| **SeaLake** (600) | 0.9553 | 0.9900 | 0.9933 / 0.9933 / **0.9933** |
| **Forest** (600) | 0.9442 | 0.9785 | 0.9884 / 0.9983 / **0.9934** |
| **Residential** (600) | 0.9119 | 0.9770 | 0.9983 / 0.9967 / **0.9975** |

### Validation confusion matrices (seed 42)
| Small CNN (scratch) | Frozen ResNet18 + head | Fine-Tuned ResNet18 (Recommended) |
| :---: | :---: | :---: |
| ![Small CNN validation confusion matrix](results/val/cnn_s42_check.png) | ![Frozen ResNet18 validation confusion matrix](results/val/frozen_s42_check.png) | ![Fine-Tuned ResNet18 validation confusion matrix](results/val/finetune_s42_check.png) |

## Where it fails
1. **Agricultural & natural vegetation (Fine-tuned ResNet18):** The four lowest-F1 classes are all farmland or vegetation: `PermanentCrop` (F1 0.9726, recall 0.9600, 20 of 500 tiles missed), `AnnualCrop` (0.9774, recall 0.9733, 16 of 600 missed), `HerbaceousVegetation` (0.9784, 10 of 600 missed) and `Pasture` (0.9788, 8 of 400 missed). Together they account for 54 of the 74 validation errors (73%) by true label. 
2. **Thin linear features (Small CNN & Frozen ResNet18):** Before fine-tuning, `Highway` (0.5395 F1 on Small CNN; 0.8996 on Frozen) and `River` (0.7025 F1 on Small CNN; 0.8956 on Frozen) are major failure modes because shallow or frozen spatial filters struggle to distinguish narrow roads and waterways cutting across background terrain. Fine-tuning adapts the backbone filters to satellite scale, lifting `Highway` to **0.9862 F1** and `River` to **0.9889 F1**.

## Failure gallery

Each gallery shows the **first 8 validation errors** of one seed-42 model, in validation-split order. The split is a shuffled stratified split, so this is effectively a random sample of each model's errors (8 of 74 for the fine-tuned model, 8 of 295 for frozen, 8 of 1,102 for the small CNN). Everything here uses the **validation** split.

How to read the figures:
- The ResNet galleries show tiles after `Resize(256) -> CenterCrop(224)`, so the outer ~6% of each edge is cropped and the tiles look soft from upscaling.
- The small CNN gallery uses that model's own transform (`Resize((64, 64))`, no crop), so it shows the whole tile.
- Eight images per model is a small sample. The reasons below are hypotheses from looking at the tiles, not findings, and I did not check any of them against the full error.

### Fine-tuned ResNet18 (recommended)

![Fine-tuned failure gallery](results\failure_gallery\funetune_failure_gallery.png)

| Position | True label | Predicted label | Reason (hypothesis) |
|---|---|---|---|
| row 1, col 1 | PermanentCrop | Highway | A thin pale line crosses a patchwork of small fields and may look like a road. |
| row 1, col 2 | AnnualCrop | SeaLake | One large, smooth teal-green field with a dark strip; colour and texture are close to water. |
| row 1, col 3 | AnnualCrop | SeaLake | Almost featureless dark green, with little texture to tell it from water. |
| row 1, col 4 | River | Pasture | A dark water strip at the top, but most of the tile is grass, so the content and the label disagree. |
| row 2, col 1 | HerbaceousVegetation | Pasture | Dark, low-contrast grassland; the two classes look alike. |
| row 2, col 2 | AnnualCrop | PermanentCrop | Mixed-colour rectangular fields; the annual/permanent difference is hard to see at 64×64. |
| row 2, col 3 | Pasture | AnnualCrop | Dark green with a thin field boundary, similar to a crop field. |
| row 2, col 4 | PermanentCrop | AnnualCrop | Diagonal stripes of brown fields; rows are not clearly an orchard or vineyard. |

Seven of the eight errors are between classes that look similar (crop vs. crop, crop vs. grass, crop vs. water). One is a crop tile predicted as Highway.

### Frozen ResNet18

![Frozen failure gallery](results\failure_gallery\frozen_failure_gallery.png)

| Position | True label | Predicted label | Reason (hypothesis) |
|---|---|---|---|
| row 1, col 1 | Highway | PermanentCrop | A multi-lane highway is clearly visible, but dark small plots dominate the surrounding area. |
| row 1, col 2 | PermanentCrop | HerbaceousVegetation | Pale scrubby terrain with green channels; it looks more like herbaceous vegetation than a plantation, so the label may be debatable. |
| row 1, col 3 | PermanentCrop | HerbaceousVegetation | Brown textured ground with faint tracks and one pale parcel; no clear tree rows. |
| row 1, col 4 | HerbaceousVegetation | Highway | A thin dark diagonal line crosses the tile and reads as a road. |
| row 2, col 1 | River | Highway | A river and a road run side by side in the same tile. |
| row 2, col 2 | River | Highway | A wide river with a road and bridge along and across it. |
| row 2, col 3 | PermanentCrop | AnnualCrop | Large pale rectangular fields that look like annual cropland. |
| row 2, col 4 | River | Highway | A river crossed by a bridge or road, with a loop road on the left. |

All three River→Highway tiles contain both a river and a road, so these may be mixed-content tiles, not a failure to see rivers. Three PermanentCrop labels (row 1 cols 2 and 3, row 2 col 3) are hard to confirm by eye at this size.

### Small CNN

![Small CNN failure gallery](results\failure_gallery\cnn_failure_gallery.png)

| Position | True label | Predicted label |
|---|---|---|
| row 1, col 1 | River | Highway |
| row 1, col 2 | Highway | PermanentCrop |
| row 1, col 3 | Residential | Industrial |
| row 1, col 4 | AnnualCrop | River |
| row 2, col 1 | PermanentCrop | AnnualCrop |
| row 2, col 2 | River | Highway |
| row 2, col 3 | Highway | River |
| row 2, col 4 | PermanentCrop | HerbaceousVegetation |

**Reason (hypothesis):** The small CNN works on the native 64×64 tile with a single 3×3 convolution, so each filter sees only a few pixels at a time. Five of its eight errors involve Highway or River, three of them confusing the two with each other, which fits a model that cannot follow thin linear structures across the tile. The ResNets get the same pixels upscaled to 224×224 and have deeper, pretrained filters. Resolution alone is not the explanation, since upscaling adds no information.


## Limitations

- **Mixed training hardware & worker counts:** All seed-42 runs and the seed-123 small CNN and frozen runs trained on a local i9-10850K CPU, while the seed-123 fine-tuned model and all seed-999 runs trained on a free Colab T4 GPU. Additionally, Runs 3 and 5 used `num_workers=2` while all other runs used `num_workers=4`, which slightly alters worker-level augmentation randomness and epoch timing. Training times are therefore reported per hardware and not pooled across devices.
- **CPU compute bottleneck for fine-tuning:** While fine-tuning ResNet18 finishes in ~36 minutes on a Colab T4 (well within the brief's one-hour limit), running the same 30 epochs on CPU takes ~4.8 hours, making full fine-tuning impractical without GPU access.
- **Unconverged small CNN baseline:** In two of three seeds, the small CNN hit its best validation loss at epoch 29 while training loss was still falling at epoch 30, meaning longer training could narrow its gap to the pretrained models slightly.
- **Noisy checkpoint selection & optimizer bloat:** Checkpoints are saved at the lowest validation loss, which fluctuates noticeably in the fine-tuned model (e.g., jumping from 0.0501 at epoch 24 to 0.0947 at epoch 28 on seed 42). Saved checkpoints also serialize full Adam optimizer state, inflating `finetune_model.pt` to 128.0 MB on disk.
- **Potential spatial autocorrelation across splits:** EuroSAT does not ship geographic coordinates or scene IDs, so a random stratified 60/20/20 split may place adjacent Sentinel-2 tiles with matching seasonal lighting and soil color into both train and test sets, slightly flattering all three models equally.

## AI use

- **Claude**
  - **Tutor:** Explained concepts and guided me step by step through `argparse` setup and `pyproject.toml` configuration.
  - **Code review:** Flagged syntax and logic bugs in my code, which I fixed myself.
  - **Boilerplate & formatting:** Generated the initial GitHub Actions CI workflow boilerplate and helped draft and format this README.
- **Gemini**
  - **Tutor & review:** Explained unfamiliar concepts (such as ImageNet-1K pretraining overlap), reviewed syntax, and helped structure, clean up, and refine this README without writing model or training code.
- **Written and verified by me**
  - Implemented the core logic, data split (`src/split.py`), small CNN architecture, freezing/fine-tuning setup, and evaluation script (`src/evaluate.py`).
  - Executed every training, benchmark, and evaluation command myself; all reported metrics, logs, and checkpoints come directly from my own runs.
  - Made all modeling, experimental, and recommendation decisions.