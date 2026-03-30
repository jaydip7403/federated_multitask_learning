# Federated Multi-Task Learning with Transfer Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-orange)](https://www.tensorflow.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-Academic-green)]()

Implementation of the paper:

> **Keçeci, C., Shaqfeh, M., Mbayed, H., & Serpedin, E.** (2025).
> _Multi-Task and Transfer Learning for Federated Learning Applications._
> IEEE Transactions on Emerging Topics in Computational Intelligence.
> DOI: [10.1109/TETCI.2025.3637797](https://doi.org/10.1109/TETCI.2025.3637797)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Results](#results)
- [Implementation Notes](#implementation-notes)
- [Citation](#citation)

---

## Overview

This repository implements a hierarchical federated learning framework that
combines **transfer learning**, **multi-task learning**, and **federated
learning** into a single unified architecture for distributed
privacy-preserving model training.

Standard federated learning trains one global model shared by all clients.
This framework extends that by allowing clients with **different but related
tasks** to cooperate — sharing a common representation while maintaining
task-specific layers that are never exposed to the central server.

**Key results on CelebA dataset (50 communication rounds):**

| Metric                                            | Value     |
| ------------------------------------------------- | --------- |
| Average accuracy — Round 0 (random init)          | 47.69%    |
| Average accuracy — Round 50                       | 75.09%    |
| Total improvement                                 | +27.40 pp |
| Central server communication reduction vs flat FL | 7.7%      |

---

## Architecture

The model partitions weights into four layer groups:

```
Input Image (224 × 224 × 3)
         │
         ▼
┌──────────────────────────────────────────────┐
│  W_pre   VGG-16 + VGGFace weights            │
│          Frozen — output: 4096-dim embedding │
└──────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────┐
│  W_com   Dense(4096, ReLU)                   │
│          Dense(2048, ReLU)                   │
│          Shared by ALL 100 clients           │
│          Aggregated at central server        │
└──────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────┐
│  W_task  Dense(1024, ReLU)                   │
│          Dense(1, Sigmoid)                   │
│          One set per task group (×5)         │
│          Aggregated at task server only      │
└──────────────────────────────────────────────┘
         │
         ▼
  Binary prediction (0 or 1)
```

**Full forward pass:**

```
h(X) = h_task( h_com( h_pre(X) ) )
```

**Aggregation equations from the paper:**

```
Eq.(1)  W_task:  ∇W_task = (1/K·N) · Σ_m  N_m · ∇W_task^(m)
Eq.(2)  W_com:   ∇W_com  = (1/T·K·N) · Σ_t Σ_m  N_m · ∇W_com^(t,m)
```

The central server **only sees W_com** — never W_task. This is the
hierarchical privacy guarantee of the framework.

---

## Dataset

This implementation uses the **CelebA (Large-scale CelebFaces Attributes)**
dataset as a substitute for the synthetic StyleGAN2 dataset used in the
original paper. Both use the same 13,792-sample scale and identical task
structure.

**Download CelebA:**

- Official page: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- Required files:
  - `img_align_celeba/` — aligned face images
  - `list_attr_celeba.csv` — binary attribute labels

**Five classification tasks:**

| Task Index | Column     | Label 0     | Label 1      |
| ---------- | ---------- | ----------- | ------------ |
| 0          | Glasses    | Not Wearing | Wearing      |
| 1          | Gender     | Male        | Female       |
| 2          | Teeth      | Not Showing | Showing      |
| 3          | Pose Angle | Sideways    | Front-Facing |
| 4          | Age Group  | Child       | Adult        |

> Labels in the CSV are in −1/+1 format and are automatically converted
> to 0/1 during preprocessing.

---

## Requirements

### Hardware

| Component | Minimum    | Recommended            |
| --------- | ---------- | ---------------------- |
| RAM       | 16 GB      | 32 GB                  |
| Storage   | 15 GB free | 50 GB free             |
| CPU       | 4 cores    | 8+ cores               |
| GPU       | Optional   | Optional (Cell 3 only) |

> **GPU is only used in Cell 3** for one-time VGGFace embedding extraction.
> The entire FL training loop runs on CPU using pure NumPy.
> After embeddings are cached, GPU is no longer needed.

### Python Packages

```
tensorflow >= 2.12.0
numpy >= 1.24.0
pandas >= 1.5.0
matplotlib >= 3.6.0
scikit-learn >= 1.2.0
Pillow >= 9.0.0
tqdm >= 4.64.0
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/jaydip7403/federated_multitask_learning.git
cd federated_multitask_learning

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install tensorflow numpy pandas matplotlib scikit-learn Pillow tqdm
```

---

## Project Structure

```
federated-multitask-learning/
│
├── notebook.ipynb               ← Complete implementation (7 cells)
├── README.md
│
├── data/                        ← Place your dataset here
│   ├── img_align_celeba/        ← Face images folder
│   └── list_attr_celeba.csv     ← Attribute labels
│
└── workdir/                     ← Created automatically at runtime
    ├── vggface_weights.h5       ← Downloaded in Cell 2  (~59 MB)
    ├── X_train.npy              ← Saved in Cell 3       (~6.6 GB)
    ├── X_test.npy               ← Saved in Cell 3       (~1.7 GB)
    ├── Y_train.npy              ← Saved in Cell 3
    ├── Y_test.npy               ← Saved in Cell 3
    ├── embeddings_train.npy     ← Saved in Cell 3       (~181 MB)
    ├── embeddings_test.npy      ← Saved in Cell 3       (~45 MB)
    ├── clients_train.pkl        ← Saved in Cell 4
    ├── ckpt_com_weights.pkl     ← Training checkpoint (every 5 rounds)
    ├── ckpt_task_weights.pkl    ← Training checkpoint (every 5 rounds)
    ├── ckpt_history.pkl         ← Training checkpoint (every 5 rounds)
    ├── ckpt_round.pkl           ← Last completed round number
    └── results.png              ← Output plot from Cell 7
```

---

## Usage

The implementation is organized as **7 sequential Jupyter notebook cells**.
Run them in order from top to bottom.

Every heavy computation is **checkpointed** — if your kernel restarts,
simply re-run the cells and each one will load from disk instead of
recomputing.

---

### Cell 1 — Config & Environment Check

Defines the `Config` class with all hyperparameters and verifies the
environment.

**Before running, update these three paths:**

```python
IMG_DIR  = '/path/to/img_align_celeba'
CSV_PATH = '/path/to/list_attr_celeba.csv'
WORK_DIR = '/path/to/workdir'
```

All other hyperparameters match the paper exactly and should not be changed.

---

### Cell 2 — Download VGGFace Weights

Downloads VGGFace weights (~58.9 MB) from the official keras-vggface
release to `WORK_DIR/vggface_weights.h5`.

Automatically skipped if the file already exists.

---

### Cell 3 — Preprocessing & Embedding Extraction

Three independently checkpointed steps:

**Step 1 — CSV loading**

- Reads `list_attr_celeba.csv`
- Converts labels −1/+1 → 0/1
- Randomly subsamples 13,792 images (seed=42)

**Step 2 — Image preprocessing**

- Resizes each image to 224×224 using bilinear interpolation
- Converts RGB → BGR channel order
- Subtracts VGGFace mean values `[93.59, 104.76, 129.19]`
- Stratified 80/20 train/test split → 11,033 train / 2,759 test
- Saves `X_train.npy`, `X_test.npy`, `Y_train.npy`, `Y_test.npy`

**Step 3 — VGGFace embedding extraction**

- Loads VGG-16 with VGGFace weights, cuts at FC7 (4096-dim output)
- Runs all images through frozen W_pre once
- Saves `embeddings_train.npy` (11033 × 4096) and
  `embeddings_test.npy` (2759 × 4096)
- Deletes W_pre from memory — GPU fully freed

> ⏱ First run: ~5–10 minutes. Subsequent runs: instant (loads from disk).

---

### Cell 4 — Client Data Distribution

Distributes 11,033 training indices across 100 clients:

- 5 task groups × 20 clients per group
- ~110–111 samples per client (uniform, non-overlapping)
- Each client stores only **indices** — images fetched on demand

Saves `clients_train.pkl`. Automatically skipped if file exists.

---

### Cell 5 — FL Core Functions

Defines all functions implementing Algorithm 1 of the paper in **pure NumPy**:

| Function              | Role                                                 |
| --------------------- | ---------------------------------------------------- |
| `relu()`, `sigmoid()` | Activation functions                                 |
| `init_glorot()`       | Glorot uniform weight initialization                 |
| `forward()`           | Full forward pass: emb → W_com → W_task → prediction |
| `backward()`          | Backpropagation through W_com and W_task             |
| `local_train()`       | SGD + momentum for E local epochs                    |
| `client_update()`     | CLIENTUPDATE from Algorithm 1                        |
| `task_update()`       | TASKUPDATE — K clients + Eq.(1) aggregation          |
| `server_update()`     | SERVERUPDATE — all tasks + Eq.(2) aggregation        |
| `evaluate()`          | Per-task binary accuracy on test set                 |

Ends with a **smoke test** that verifies weights are updating correctly.

---

### Cell 6 — Training Loop (50 Rounds)

Runs the complete FL experiment. Prints live progress:

```
 Rnd    Glasses    Gender     Teeth Pose Angle  Age Group       Avg    Time
==========================================================================
    1      93.29     58.54     53.43      53.03      77.85     67.23   37.8s
    2      93.29     58.54     53.43      57.88      77.85     68.20   36.3s
  ...
   50      93.29     74.52     63.72      65.75      78.18     75.09   37.3s
```

**Checkpointing:** weights and history saved every 5 rounds.
On kernel restart, training **automatically resumes** from the last
saved checkpoint — no rounds are lost.

> ⏱ Expected time: ~30–40 minutes total (≈37 seconds per round on
> Intel i7-9700).

---

### Cell 7 — Results & Visualization

Generates:

- **Left plot** — Test accuracy vs. communication rounds for all 5 tasks
  (reproduces Fig. 3 of the paper)
- **Right plot** — Final accuracy bar chart at round 50
- **Accuracy table** — Values at rounds 0, 1, 10, 25, 50
  (reproduces Table III of the paper)
- **Communication cost analysis** — Hierarchical vs. flat FL comparison

Saves the figure to `workdir/results.png`.

---

## Results

### Accuracy Progression

| Task        | Round 0    | Round 1    | Round 10   | Round 25   | Round 50   |
| ----------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| Glasses     | 7.43%      | 93.29%     | 93.29%     | 93.29%     | 93.29%     |
| Gender      | 58.54%     | 58.54%     | 58.57%     | 63.86%     | 74.52%     |
| Teeth       | 46.61%     | 53.43%     | 53.43%     | 61.07%     | 63.72%     |
| Pose Angle  | 53.90%     | 53.03%     | 61.73%     | 61.36%     | 65.75%     |
| Age Group   | 71.98%     | 77.85%     | 77.85%     | 77.85%     | 78.18%     |
| **Average** | **47.69%** | **67.23%** | **68.97%** | **71.49%** | **75.09%** |

### Communication Cost

| Metric                           | Flat FL       | Hierarchical FL |
| -------------------------------- | ------------- | --------------- |
| Params at central server / round | 2,727,116,900 | 2,517,196,800   |
| Params at task servers / round   | 0             | 104,960,050     |
| Central server reduction         | —             | **7.7%**        |

---

## Implementation Notes

### Why Pure NumPy for the FL Training Loop?

TensorFlow 2.16+ (Keras 3) does not fully release GPU memory between
repeated `build → train → destroy` model cycles inside a loop. With
25 client updates per round × 50 rounds = 1,250 sequential model
instantiations, this causes progressive GPU memory exhaustion.

The pure NumPy implementation is **mathematically identical** to using
Keras — same SGD+momentum equations, same backpropagation, same
aggregation formulas — but gives complete memory control with zero
framework overhead.

### Why Pre-compute VGGFace Embeddings?

`W_pre` is completely frozen throughout the experiment. Running every
image through VGG-16 repeatedly would recompute identical values
1,250+ times. Pre-computing once saves hours of redundant GPU work
with **zero mathematical difference** — the FL training loop is
identical either way since gradients through a frozen layer are always
zero.

### Reproducibility

All stochastic operations use fixed seeds:

| Operation                           | Seed |
| ----------------------------------- | ---- |
| Dataset subsampling                 | 42   |
| Train/test split                    | 42   |
| Client data distribution            | 42   |
| FL client selection (all 50 rounds) | 0    |

Running the notebook produces identical results across machines.

---

## Hyperparameters

All values match the paper exactly:

| Parameter                               | Value                | Source          |
| --------------------------------------- | -------------------- | --------------- |
| Total clients                           | 100                  | Paper Section V |
| Task groups                             | 5                    | Paper Section V |
| Clients per task group                  | 20                   | Paper Section V |
| K (clients selected per task per round) | 5                    | Paper Section V |
| R (communication rounds)                | 50                   | Paper Section V |
| E (local epochs per round)              | 3                    | Paper Section V |
| Batch size                              | 16                   | Paper Section V |
| Optimizer                               | SGD + momentum       | Paper Section V |
| Learning rate                           | 0.01                 | Paper Section V |
| Momentum                                | 0.9                  | Paper Section V |
| Loss function                           | Binary cross-entropy | Paper Section V |
| W_pre output dim                        | 4096                 | Paper Section V |
| W_com dims                              | 4096 → 2048          | Paper Section V |
| W_task dims                             | 1024 → 1             | Paper Section V |

---

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{kececi2025multitask,
  author  = {Ke{\c{c}}eci, Cihat and Shaqfeh, Mohammad and
             Mbayed, Hayat and Serpedin, Erchin},
  title   = {Multi-Task and Transfer Learning for
             Federated Learning Applications},
  journal = {IEEE Transactions on Emerging Topics in
             Computational Intelligence},
  year    = {2025},
  doi     = {10.1109/TETCI.2025.3637797}
}
```

---

## Acknowledgements

- **VGGFace weights** from the
  [keras-vggface](https://github.com/rcmalli/keras-vggface) repository
  by Refik Can Malli.
- **CelebA dataset** from the
  [MMLAB](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html),
  The Chinese University of Hong Kong.

---

## License

This implementation is provided for **academic and research purposes only**.

- The CelebA dataset is subject to its own terms of use:
  http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- The VGGFace weights are subject to the terms of the original
  keras-vggface repository:
  https://github.com/rcmalli/keras-vggface
