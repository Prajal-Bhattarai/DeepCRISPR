| Model | Input features | Val MSE | Test MAE | Test RMSE | Test R² | Test Pearson | Test Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean prediction | None (training-set mean) | 0.0286 | 0.1342 | 0.1688 | -0.0004 | n/a | n/a |
| Cell-line mean | Cell line only | 0.0285 | 0.1341 | 0.1683 | 0.0046 | 0.0747 | 0.0024 |
| Ridge on k-mers | k-mer (k=1-3) frequencies of sgRNA | 0.0273 | 0.1315 | 0.1663 | 0.0280 | 0.1697 | 0.1704 |
| Ridge on k-mers + cell line | k-mer frequencies + cell-line one-hot | 0.0273 | 0.1314 | 0.1660 | 0.0321 | 0.1813 | 0.1652 |
