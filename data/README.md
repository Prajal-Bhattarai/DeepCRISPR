# Data

The dataset is **not stored in this repository** (see `.gitignore`). Place the workbook here:

```
data/13059_2018_1459_MOESM5_ESM.xlsx
```

## Source

"Additional file 5: The datasets used for the study of sgRNA on-target efficacy prediction",
supplementary material of the Genome Biology article with identifier `13059_2018_1459`
(Chuai et al., *DeepCRISPR*, Genome Biology 19, 80 (2018), DOI 10.1186/s13059-018-1459-4).
Download it from the article page's "Supplementary information" section. Check the publisher's
licence terms before redistributing the file; if redistribution is allowed you may delete the
`data/*.xlsx` line in `.gitignore` and commit it (about 1 MB).

## Expected contents (verified on the file used for this project)

Four sheets, one per human cell line: `hct116`, `hek293t`, `hela`, `hl60`.
Columns in each sheet: `Chromosome`, `Start`, `End`, `Strand`, `sgRNA`, `Normalized efficacy`.

| Sheet | Rows |
|---|---:|
| hct116 | 4,239 |
| hek293t | 2,333 |
| hela | 8,101 |
| hl60 | 2,076 |
| **Total** | **16,749** (12,465 unique sgRNAs) |

Checks run by `python main.py prepare` (report in `results/metrics/data_report.json`): no missing values,
all sequences 23 nt over {A, C, G, T}, no duplicate sgRNA within a cell line, efficacy between 0 and 1.
Generated files such as `data/processed/split_assignment.csv` are git-ignored and recreated on demand.
