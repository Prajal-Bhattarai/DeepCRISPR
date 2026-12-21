# DeepCRISPR: Enhancing Genome Editing Accuracy Using Deep Neural Networks

A PyTorch project that trains a 1D convolutional neural network (CNN) to predict the **normalized on-target
efficacy** of CRISPR-Cas9 single-guide RNAs (sgRNAs) from their nucleotide sequence. It is a **regression**
problem evaluated with a leakage-free split, compared against simple baselines, and wrapped in a
command-line prediction tool.

> **Scope.** This is an educational / portfolio project built on a public dataset. It predicts a
> normalized efficacy score for a sequence, **not** clinical editing outcomes, and it makes no claim that a
> guide will perform as predicted in an experiment. It is an independent re-implementation exercise and is not
> the original DeepCRISPR tool published by the dataset's authors.

## Table of contents
1. [Biological background](#biological-background)
2. [Problem statement and objectives](#problem-statement-and-objectives)
3. [Dataset](#dataset)
4. [Preprocessing and one-hot encoding](#preprocessing-and-one-hot-encoding)
5. [Models](#models)
6. [Training methodology](#training-methodology)
7. [Evaluation metrics](#evaluation-metrics)
8. [Results](#results)
9. [Installation](#installation)
10. [Usage](#usage)
11. [Project structure](#project-structure)
12. [Technologies](#technologies)
13. [Limitations](#limitations)
14. [Future improvements](#future-improvements)
15. [References and attribution](#references-and-attribution)

## Biological background

CRISPR-Cas9 edits DNA by using a guide RNA (sgRNA) to direct the Cas9 nuclease to a matching DNA site. For
*S. pyogenes* Cas9 the guide has a 20-nucleotide target-matching region, and the target must be followed by an
`NGG` PAM (protospacer-adjacent motif). Different guides cut with very different efficiency, so being able to
rank candidate guides computationally is useful when designing experiments.

## Problem statement and objectives

**Given** a 23-nt sgRNA sequence (20-nt guide + 3-nt `NGG`), **predict** its normalized efficacy, a continuous value.

Objectives:
- build a validated preprocessing and training pipeline that prevents sequence-level data leakage;
- train a baseline 1D CNN on sequence alone;
- test, rather than assume, whether adding the **cell line** as an input helps;
- compare against mean-prediction and k-mer ridge-regression baselines on identical partitions;
- report honest metrics (MAE, RMSE, R², Pearson, Spearman), overall and per cell line.

## Dataset

Supplementary *Additional file 5* of the Genome Biology DeepCRISPR article (see [references](#references-and-attribution)).
The workbook has four sheets, one per human cell line. The numbers below were verified from the file by
`python main.py prepare`.

| Cell line | Observations | Mean efficacy | Std |
|---|---:|---:|---:|
| HCT116 | 4,239 | 0.254 | 0.172 |
| HEK293T | 2,333 | 0.238 | 0.120 |
| HeLa | 8,101 | 0.257 | 0.182 |
| HL60 | 2,076 | 0.232 | 0.114 |
| **Total** | **16,749** | | |

- 12,465 unique sgRNAs: 8,248 appear in one cell line, 4,150 in two, 67 in three.
- All sequences are 23 nt over {A, C, G, T}; no missing values; no duplicate sgRNA within a cell line.
- Every sequence ends in `GG`, so the last two positions carry no information for the model.
- Efficacy ranges from 0 to 1 and is **normalized**; it is not an absolute editing percentage.
- The file is not committed; see [`data/README.md`](data/README.md) for how to obtain it.

![Efficacy distribution](results/plots/eda_efficacy_distribution.png)
![Boxplot by cell line](results/plots/eda_boxplot_by_cell_line.png)

## Preprocessing and one-hot encoding

1. **Validation** (`src/preprocessing.py`): required columns, missing values, sequence length, alphabet and finite
   targets are checked. Problems raise an error; **no rows are dropped**. Only whitespace/case normalisation of
   sequences is applied.
2. **Leakage-free split.** The 12,465 *unique* sequences are shuffled (`RandomState(42)`) and cut 70/15/15, and every
   row of a sequence (all its cell lines) follows it into the same partition.

   | Partition | Unique sgRNAs | Rows |
   |---|---:|---:|
   | Train | 8,725 | 11,769 |
   | Validation | 1,869 | 2,481 |
   | Test | 1,871 | 2,499 |

   Pairwise sequence overlap is checked on every run and is 0. This is the split from the original notebook,
   reproduced exactly.
3. **One-hot encoding.** `A, C, G, T` map to `[1,0,0,0]`, `[0,1,0,0]`, `[0,0,1,0]`, `[0,0,0,1]`, so each sequence becomes a
   `(23, 4)` matrix. Unknown characters, wrong lengths and missing sequences raise `ValueError`.
4. **Cell line** is encoded as an integer index (one-hot inside the cell-line-aware model).

## Models

Two CNNs share the same convolutional trunk. They answer **different questions**:

| Model | Input | Predicts |
|---|---|---|
| `sequence_cnn` | sgRNA only | efficacy of this sequence, averaged over whatever cell lines it was observed in |
| `cellline_cnn` | sgRNA + cell line | efficacy of this sequence **in the given cell line** |

```mermaid
flowchart TD
    A["One-hot sgRNA<br/>[B, 23, 4]"] --> B["Permute<br/>[B, 4, 23]"]
    B --> C["Conv1d 4→32, k=3 + ReLU<br/>[B, 32, 21]"]
    C --> D["MaxPool1d k=2<br/>[B, 32, 10]"]
    D --> E["Conv1d 32→64, k=3 + ReLU<br/>[B, 64, 8]"]
    E --> F["MaxPool1d k=2<br/>[B, 64, 4]"]
    F --> G["Flatten<br/>[B, 256]"]
    CL["Cell-line one-hot [B, 4]<br/>(cellline_cnn only)"] -.-> H
    G --> H["Linear 256→64 + ReLU<br/>(260→64 for cellline_cnn)"]
    H --> I["Linear 64→1"]
    I --> J["Predicted normalized efficacy<br/>[B]"]
```

The sequence-only model has 23,137 trainable parameters (about 0.1 MB; 23,393 for the cell-line-aware model), far below the memory limit of a 4 GB GPU. Optional
dropout and batch normalisation are available but **off by default**; the `sweep` command compares them on the
validation set.

## Training methodology

- Adam, learning rate 0.001, MSE loss, batch size 32 (all in `configs/config.yaml`).
- Validation loss is computed every epoch; training stops after 15 epochs without improvement (configurable).
- The checkpoint with the lowest validation loss is saved and restored.
- Seeds are set for Python, NumPy and PyTorch; cuDNN is deterministic; the training DataLoader uses a seeded generator.
- CUDA is used when available, with CPU fallback.
- **The test set is never loaded during training or model selection.** The CNN to keep (`models/best_model.pth`) is
  chosen by validation MSE; ridge strength is also chosen on validation data. The test set is evaluated once per model.

## Evaluation metrics

| Metric | What it tells you |
|---|---|
| MAE | average absolute error, in efficacy units |
| MSE / RMSE | squared error; RMSE is in efficacy units and penalises large mistakes |
| R² | share of target variance explained; 0 = no better than predicting the training mean, can be negative |
| Pearson | linear correlation between predictions and truth |
| Spearman | rank correlation: does the model order guides correctly? |

R² and correlations are **not** accuracy percentages. Metrics are reported overall and per cell line, as JSON/CSV in `results/`.

## Results

### Baselines (executed; test set, 2,499 rows)

| Model | Input features | Test MAE | Test RMSE | Test R² | Test Pearson | Test Spearman |
|---|---|---:|---:|---:|---:|---:|
| Mean prediction | none | 0.1342 | 0.1688 | -0.0004 | n/a | n/a |
| Cell-line mean | cell line only | 0.1341 | 0.1683 | 0.0046 | 0.0747 | 0.0024 |
| Ridge on k-mers | k-mer (k=1-3) frequencies | 0.1315 | 0.1663 | 0.0280 | 0.1697 | 0.1704 |
| Ridge on k-mers + cell line | k-mers + cell-line one-hot | 0.1314 | 0.1660 | 0.0321 | 0.1813 | 0.1652 |

(Pearson is undefined for a constant prediction.) These come from `python main.py baselines`; full tables are in
`results/experiment_results/model_comparison.md`. Even a tuned linear model on k-mer features explains only about
3% of the variance, so this is a noisy, hard task and large gains should not be expected.

### CNNs

<!-- CNN_RESULTS_START -->
**Not yet filled in.** The CNN rows come from running `python main.py all` on a machine with PyTorch installed.
That command writes `results/experiment_results/model_comparison.md` (all six models), the loss curves,
actual-vs-predicted, residual, error and per-cell-line plots to `results/plots/`, and
`results/experiment_results/selected_model.json`. Paste the generated table here and describe it based on
what it shows, including whether `cellline_cnn` actually beats `sequence_cnn`.
<!-- CNN_RESULTS_END -->

## Installation

```bash
git clone https://github.com/Prajal-Bhattarai/DeepCRISPR.git
cd DeepCRISPR
python -m venv .venv && source .venv/bin/activate      # or reuse your existing .venv
pip install -r requirements.txt                       # keeps an already-installed CUDA build of torch
# put the dataset in data/ (see data/README.md)
```

## Usage

```bash
python main.py prepare                       # validate data, build split, EDA plots
python main.py baselines                     # mean + k-mer ridge baselines
python main.py train --model sequence_cnn    # sequence-only CNN
python main.py train --model cellline_cnn    # cell-line-aware CNN
python main.py evaluate --checkpoint models/sequence_cnn.pth   # test-set evaluation
python main.py compare                       # experiment table + comparison plot
python main.py sweep --model sequence_cnn    # optional, validation-only
python main.py all                           # the whole pipeline, in order
pytest                                       # unit tests
```

Useful flags: `--device cpu|cuda`, `--epochs`, `--patience`, `--lr`, `--weight-decay`, `--dropout`, `--batch-norm`,
`--batch-size`, `--seed`. Defaults live in `configs/config.yaml`. `all` copies the CNN with the best **validation**
MSE to `models/best_model.pth`.

### Prediction example

```bash
python main.py predict --sequence CTTGCTCGCGCAGGACGAGGCGG
python main.py predict --sequence CTTGCTCGCGCAGGACGAGGCGG --cell-line HEK293T   # if the selected model is cell-line-aware
```

The tool validates the sequence (23 nt, A/C/G/T), applies the training-time encoding, loads the checkpoint and prints
a normalized-efficacy prediction with a reminder that it is a model output, not a guaranteed biological result.

## Project structure

```text
DeepCRISPR/
├── configs/config.yaml        # seeds, paths, hyper-parameters
├── data/                      # dataset goes here (not committed); README explains how to get it
├── models/                    # trained checkpoints (best_model.pth, sequence_cnn.pth, ...)
├── notebooks/                 # 01 exploration, 02 preprocessing, 03 model development, 04 evaluation
├── results/                   # metrics/, plots/, experiment_results/
├── src/
│   ├── preprocessing.py       # validation, one-hot encoding, leakage-free split
│   ├── data_loader.py         # workbook -> validated DataFrame -> split
│   ├── dataset.py             # PyTorch Dataset / DataLoader
│   ├── model.py               # SequenceCNN, CellLineCNN, checkpoint I/O
│   ├── train.py               # training loop, early stopping
│   ├── evaluate.py            # metrics, test evaluation
│   ├── baselines.py           # mean and k-mer ridge baselines
│   ├── experiments.py         # prepare / compare / select / sweep / all
│   ├── predict.py             # single-sequence inference
│   ├── visualization.py       # plots
│   └── utils.py               # config, seeding, device, JSON
├── tests/                     # pytest unit tests
├── main.py                    # command-line interface
├── requirements.txt
└── LICENSE
```

## Technologies

Python, PyTorch, NumPy, pandas, scikit-learn, SciPy, Matplotlib, PyYAML, openpyxl, pytest, Jupyter.

## Limitations

- **Exact-sequence separation is not independence.** Different sgRNAs can be near-identical or target the same
  genomic region, so the test score may still be somewhat optimistic. The workbook also contains `Chromosome`/`Start`/`End`,
  which would allow a stricter locus-level split.
- Rows of one sgRNA in different cell lines share a partition, so the cell-line-aware model is tested on unseen
  *sequences*, not unseen cell lines.
- Efficacy is normalized per dataset; values from different cell lines/experiments are not strictly comparable, and the
  value is not an absolute editing rate.
- Human cell lines and SpCas9-style `NGG` guides only; no off-target prediction; no epigenetic or genomic-context features.
- The last two positions (`GG`) are constant, and with a single split and seed, small differences between models may be within noise.
- Predictions are research estimates and must not be used as clinical or experimental guarantees.

## Future improvements

- Locus- or similarity-aware splits and repeated seeds / cross-validation with confidence intervals.
- Padding, wider kernels, residual or attention blocks, and per-cell-line output heads.
- Genomic-context and epigenetic features; evaluation on external datasets.
- Learning-rate scheduling and a larger, validation-only hyper-parameter search.

## References and attribution

- Dataset: Additional file 5 of Chuai G. et al., "DeepCRISPR: optimized CRISPR guide RNA design by deep learning",
  *Genome Biology* 19, 80 (2018). DOI: 10.1186/s13059-018-1459-4. <!-- derived from the supplementary file name; verify details at the publisher's page -->
  The dataset belongs to its original authors and is used here for educational purposes under its original terms.
- Code: MIT License (see `LICENSE`); the licence covers the code only, not the dataset.
