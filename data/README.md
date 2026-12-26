# Data

Raw and processed data are **not committed** (see `.gitignore`). They are reproduced by the scripts.

## Dataset used

| | |
|---|---|
| File | "Additional file 5" supplementary Excel from Chuai et al., *Genome Biology* 2018, 19:80 |
| Place at | `data/raw/additional_file_5.xlsx` (path set in `configs/base.yaml`) |
| Content | sgRNA on-target knockout efficacy for four human cell lines (HCT116, HEK293T, HeLa, HL60) |
| Columns | Chromosome, Start, End, Strand, sgRNA (23 nt: 20-nt protospacer + PAM), Normalized efficacy |
| Target | `Normalized efficacy` (continuous, regression) |

Download it from the article's supplementary material:
<https://doi.org/10.1186/s13059-018-1459-4>

## Provenance and licence: complete before publishing

- The article states that CC0 applies to data made available *in the article* unless otherwise stated.
  The efficacy values in this file were, to our understanding, aggregated by the authors from earlier
  published screens. **Identify those original studies, and read their data terms, before redistributing
  anything.** Record them here:
  - [ ] original study for each cell line: ______
  - [ ] how each study's values were normalised: ______
  - [ ] licence / terms of each: ______
- Labels from different sources and normalisations are pooled, so batch effects between cell lines are
  possible. Treat cross-cell-line comparisons cautiously.

## Documented statistics

`python -m scripts.prepare_data` prints and saves (in `data/processed/meta.json`): sample count,
sequence-length distribution, label summary, missing values, invalid nucleotides, duplicate rows,
sequences with conflicting labels across cell lines, split sizes and a nearest-neighbour similarity report.
Copy the numbers you report from that file; do not type them from memory.

## Preprocessing decisions

1. Sequences are upper-cased, `U` becomes `T`; rows with missing values, non-ACGT characters or length
   other than 23 are dropped and counted in the log.
2. Exact duplicate `(sequence, cell_line, label)` rows are dropped. The same sequence measured in
   different cell lines is **kept** (these are distinct observations).
3. Splits are by **unique sequence** (70/15/15, seeded). Every row of a sequence goes to the same
   partition, so no sequence appears in two partitions.
4. Exact grouping does not prevent near-duplicate leakage. The similarity report quantifies it
   (minimum Hamming distance from each val/test sequence to the training set).
5. Target transform defaults to `none`. `standardize` is available (fit on the training set only);
   metrics are always computed on the original scale.
