# DeepCrispr

Deep learning for predicting CRISPR-Cas9 sgRNA on-target efficacy from sequence.

This project trains and compares three neural architectures and five baselines on a pooled four-cell-line dataset,
estimates uncertainty with bootstrap intervals, and analyses which sequence positions the trained model responds to.

**Author:** Prajal Bhattarai · **License:** MIT


- Sequence carries a real but modest signal: the final CNN reaches test R² = 0.106 (95% CI 0.079 to 0.130).
- The sequence-only CNN is the best neural model. It beats the MLP clearly and the CNN-BiLSTM, which added complexity without benefit.
- The CNN is comparable to gradient boosting, not better (test RMSE difference -0.0026 to +0.0010, 95% CI).
- Adding the cell line as an input gave no clear gain.
- The pooled models fail on hek293t (test R² = -0.14), whose labels do not follow the sequence preferences of the other three cell lines.
- The model's position profile is stable across seeds and concentrated at PAM-proximal positions 18 to 20.

## Pipeline

| Stage | What it does |
|---|---|
| Validation | Checks for missing values, invalid bases, sequence length, duplicates and conflicting labels |
| Preprocessing | Cleaning log, one-hot encoding (23 × 4) |
| Splitting | 70/15/15 split by unique sequence with asserted zero overlap, plus a nearest-neighbour similarity report |
| Models | MLP, multi-kernel 1D CNN, CNN-BiLSTM; mean, median, ridge, random forest and gradient-boosting baselines |
| Training | Config-driven, seeded; AdamW, LR scheduling, early stopping, gradient clipping, checkpointing |
| Selection | Five seeds per model and a bootstrap over validation sequences; final model chosen before the test set was used |
| Evaluation | One test-set evaluation, bootstrap intervals, per-cell-line breakdown, cell-line ablation |
| Explainability | In-silico mutagenesis and gradient × input saliency, checked across seeds |

## Dataset

**Source:** Additional file 5 of Chuai G. et al., *Genome Biology* 19:80 (2018), doi:10.1186/s13059-018-1459-4.
The file is not included in this repository. See [`data/README.md`](data/README.md) for download instructions and
preprocessing decisions.

The labels were pooled from four earlier studies by the article's authors and normalized by collaborative filtering
followed by rank normalization, so they are not raw efficacies. The article is CC BY 4.0, and it states that a CC0
waiver applies to data made available in the article unless otherwise stated.

| Item | Value |
|---|---|
| Rows / unique sequences | 16,749 / 12,465 |
| Rows per cell line | hela 8,101 · hct116 4,239 · hek293t 2,333 · hl60 2,076 |
| Sequence length | 23 nt (20-nt protospacer + PAM) |
| Missing values / invalid bases | 0 / 0 |
| Sequences measured in more than one cell line | 4,217 |
| Label mean / std / range | 0.2505 / 0.1649 / 0.0 to 1.0 |
| Split, unique sequences | train 8,726 · validation 1,870 · test 1,869 |
| Split, rows | train 11,715 · validation 2,519 · test 2,515 |

All rows of a sequence go to the same split. Because exact grouping cannot catch near-duplicates, the mean nearest-neighbour
Hamming distance to the training set was measured: about 7.0, with only 0.5% (validation) and 0.6% (test) of sequences
within 4 mismatches (substitutions only).

## Models and training

| Model | Architecture | Parameters |
|---|---|---|
| MLP | Flatten, Dense 256-128-64 (ReLU, dropout 0.3), linear output | 65,025 |
| CNN (final) | Parallel Conv1d (kernels 3, 5, 7; 64 channels each) + BatchNorm + ReLU, MaxPool, Dense 128, dropout 0.3 | 275,009 |
| CNN-BiLSTM | Conv1d (k = 5), BiLSTM (64 hidden), mean and max pooling, Dense 64, dropout 0.3 | 84,545 |

MSE loss; AdamW (lr 1e-3, weight decay 1e-4); batch size 64; ReduceLROnPlateau (factor 0.5, patience 5); early stopping on
validation loss (patience 15, at most 100 epochs); gradient clipping at 1.0. Targets are used on their original scale.
Every neural model was trained with seeds 42, 1, 2, 3 and 4 using default hyperparameters; no tuning was done.

Runs were made on Google Colab with a Tesla T4 GPU, Python 3.13 and PyTorch `<fill in full version string>`.

## Results

### Test set (mean ± std over 5 seeds; baselines are single fits)

| Model | RMSE | R² | Pearson | Spearman |
|---|---|---|---|---|
| Mean predictor | 0.1670 | -0.001 | n/a | n/a |
| Median predictor | 0.1728 | -0.072 | n/a | n/a |
| Ridge | 0.1591 | 0.091 | 0.302 | 0.288 |
| Random forest | 0.1589 | 0.094 | 0.310 | 0.294 |
| Gradient boosting | 0.1586 | 0.097 | 0.313 | 0.296 |
| MLP | 0.1596 ± 0.0008 | 0.085 ± 0.009 | 0.306 ± 0.015 | 0.285 ± 0.020 |
| CNN-BiLSTM | 0.1612 ± 0.0008 | 0.068 ± 0.009 | 0.273 ± 0.011 | 0.270 ± 0.012 |
| **CNN (final)** | **0.1578 ± 0.0005** | **0.106 ± 0.006** | **0.334 ± 0.003** | **0.296 ± 0.008** |
| CNN + cell line (ablation) | 0.1574 ± 0.0004 | 0.110 ± 0.005 | 0.337 ± 0.007 | 0.287 ± 0.010 |

![Model comparison on the test set](results/figures/model_comparison_test.png)

Bootstrap over unique test sequences (1,000 resamples): CNN RMSE 95% CI [0.1523, 0.1637]; R² 95% CI [0.0792, 0.1301];
CNN minus gradient boosting RMSE 95% CI [-0.0026, +0.0010].

![Actual vs predicted, test set](results/figures/cnn_test_actual_vs_pred.png)
![Residuals, test set](results/figures/cnn_test_residuals.png)
![Training and validation loss](results/figures/cnn_loss.png)

### Model selection on validation (mean ± std over 5 seeds)

| Model | RMSE | R² | Spearman |
|---|---|---|---|
| Mean predictor | 0.1622 | 0.000 | n/a |
| Gradient boosting | 0.1564 | 0.070 | 0.269 |
| MLP | 0.1572 ± 0.0002 | 0.060 ± 0.002 | 0.247 ± 0.014 |
| CNN-BiLSTM | 0.1568 ± 0.0003 | 0.065 ± 0.004 | 0.255 ± 0.007 |
| **CNN** | **0.1547 ± 0.0001** | **0.090 ± 0.001** | 0.277 ± 0.007 |
| CNN + cell line | 0.1542 ± 0.0004 | 0.095 | 0.278 |

| Bootstrap comparison (validation) | RMSE difference | 95% CI |
|---|---|---|
| CNN vs MLP | -0.0026 | [-0.0039, -0.0012] |
| CNN vs gradient boosting | -0.0017 | [-0.0035, +0.00003] |
| CNN + cell line vs CNN | -0.0004 | [-0.0010, +0.0001] |

### Per cell line (test, final CNN, mean of 5 seeds)

| Cell line | Rows | RMSE | R² | Pearson | Spearman |
|---|---|---|---|---|---|
| hela | 1,223 | 0.1774 | 0.126 | 0.382 | 0.359 |
| hct116 | 640 | 0.1556 | 0.103 | 0.326 | 0.319 |
| hl60 | 314 | 0.1011 | 0.110 | 0.337 | 0.372 |
| hek293t | 338 | 0.1272 | -0.142 | -0.077 | -0.094 |

The pooled R² hides the hek293t failure because hela and hct116 make up about 75% of rows. The same pattern appears on
validation (hek293t R² = -0.20) and the cell-line input does not fix it. In the training data, a C at position 18 correlates
with efficacy in hct116 (Spearman +0.21), hela (+0.21) and hl60 (+0.12) but not in hek293t (-0.07). A hek293t-only
gradient-boosting model reaches a validation Spearman of +0.16, so some signal exists that the pooled models do not use.
Per-cell-line estimates rest on 300 to 1,200 rows and are rough.

## Explainability

For the final CNN, in-silico mutagenesis (each position set to each other nucleotide) and gradient × input saliency were
computed on test sequences.

![Perturbation importance by position](results/figures/cnn_perturbation_position.png)
![Mean change in prediction when mutated to each base](results/figures/cnn_perturbation_to_base.png)
![Saliency by position](results/figures/cnn_saliency_position.png)

- **Stable across seeds:** the position profiles correlate at 0.97 to 0.99, and positions 18, 19 and 20 are the top three in every seed.
- **Where:** sensitivity is concentrated at PAM-proximal positions 14 to 20, peaking at 18; positions 2 to 13 have small effects.
  The largest average single-substitution effect is about 0.04, against a label standard deviation of 0.165.
- **What:** at position 18, changing to C raises the prediction most, and changing to T or A lowers it. Changing to T at
  positions 17 to 20 lowers it generally. The preference for C at position 18 is in the same direction as the one
  described by Chuai et al. (2018).

**Caveats**

1. Positions 22 and 23 are G in every sequence (the PAM GG), so their low importance is an artefact and carries no meaning.
2. T at positions 17 to 20 occurs only in hek293t and hl60 (about 26% of training rows), where the data disagree
   (T-count correlation with label: hl60 -0.21, hek293t +0.07). Because T presence also separates cell lines with different label spread, part of this
   effect may reflect study differences rather than sequence biology. This is a hypothesis and was not tested.
   The C-at-18 result is better supported: it holds within hct116, hela and hl60 separately.
3. These are average single-position effects of a model with R² about 0.1. They describe what the model responds to, not
   biological mechanisms, and they do not capture interactions between positions.

## Installation

```bash
git clone https://github.com/Prajal-Bhattarai/DeepCrispr.git
cd DeepCrispr
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Only free, open-source tools are used. The code runs on CPU and uses CUDA automatically when available. It also runs
in Google Colab with a GPU runtime (prefix the commands below with `!`).

## Usage

1. Download Additional file 5 from the article (see [`data/README.md`](data/README.md)) in a browser and save it as
   `data/raw/additional_file_5.xlsx`. Scripted downloads from the hosting site may return a bot-check page instead of the file.
2. Run everything with `bash scripts/run_all.sh`, or step by step:

```bash
python -m scripts.validate_data                          # validation report
python -m scripts.prepare_data                           # cleaning, grouped split, similarity report
python -m scripts.baselines                              # baselines (validation metrics)
python -m scripts.train --config configs/cnn.yaml        # also mlp.yaml, cnn_bilstm.yaml, cnn_cellline.yaml
python -m scripts.train --config configs/cnn.yaml --seed 1   # repeat for seeds 1 to 4
python -m scripts.evaluate --runs mlp cnn cnn_bilstm     # test set: run once, after the model is chosen
python -m scripts.explain --run cnn                      # perturbation and saliency
```

Hyperparameters are in `configs/*.yaml` (`base.yaml` is inherited by the model configs). Seeds are fixed, but library
versions and hardware can change results slightly, so expect numbers close to those above, not identical.

## Project structure

```
DeepCrispr/
├── configs/        YAML configs
├── data/           raw/ and processed/ (not committed), data/README.md
├── notebooks/      exploration, preprocessing, model development, evaluation
├── scripts/        validate_data, prepare_data, baselines, train, evaluate, explain, run_all.sh
├── src/
│   ├── data/       loader, validation, encoding, preprocessing, dataset
│   ├── models/     mlp, cnn, cnn_bilstm
│   ├── training/   trainer
│   ├── evaluation/ metrics, plots, explain
│   └── utils/      seeding, config loading
├── tests/          pytest suite
├── results/        figures/ and metrics/ (generated)
└── checkpoints/    saved weights (generated, not committed)
```

## Testing

```bash
pytest -q
```

39 tests cover data validation, nucleotide encoding, grouped splitting, similarity computation, target scaling, dataset
shapes, forward and backward passes of every model, training (checkpointing, early stopping, loss reduction), metrics
against hand-computed values, the perturbation analysis, and an end-to-end run from raw Excel to a trained model. Tests use
small random data only to exercise code paths; no reported result comes from synthetic data.

## Limitations

- **Pooled, normalized labels.** Four earlier studies were integrated with collaborative-filtering and rank normalization,
  so labels are not raw efficacies and study-level differences are possible.
- **Rows are not independent.** 4,217 sequences appear in more than one cell line, and 60% of the sequences shared by
  hct116 and hela (2,506 of 4,181) have identical labels. The effective sample size is closer to 12,465 than 16,749.
- **Library design differs by cell line.** For example, hct116 and hela contain no T at positions 17 to 20, so some learned
  sequence effects may reflect study differences.
- **hek293t is not predicted** by the pooled models, and the cell-line input does not fix it.
- **Modest effect size.** R² is about 0.1.
- **Small near-duplicate overlap** (0.5% to 0.6% of validation and test sequences within 4 substitutions; insertions and
  deletions were not considered).
- **No hyperparameter tuning**, one data split, default settings throughout.
- **No external validation set**, and no test of other Cas9 variants or cell types.
- **Sequence only**, with no chromatin or epigenetic context.
- Validation numbers are slightly optimistic because the training epoch was chosen on the same set; the test set was
  used once for the model comparison, and later test-set analyses (per cell line, bootstrap) were descriptive only.

## Future work

- Cell-line-specific heads or per-study models, motivated by the hek293t result.
- Repeated or similarity-clustered splits to measure split-to-split variance.
- Hyperparameter tuning on validation only.
- Evaluation on an independent dataset.
- Epigenetic features and attention models, if validation results justify them.

## Dataset citation

Chuai G., Ma H., Yan J., et al. DeepCRISPR: optimized CRISPR guide RNA design by deep learning. *Genome Biology* 19, 80 (2018).
doi:10.1186/s13059-018-1459-4

## License

MIT, see [`LICENSE`](LICENSE). The dataset is not included; follow the terms stated in the article above.
