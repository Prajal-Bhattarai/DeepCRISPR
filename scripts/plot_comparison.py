"""One-row-per-model comparison figure from results/metrics/test_metrics.csv.
Usage: python -m scripts.plot_comparison"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

df = pd.read_csv("results/metrics/test_metrics.csv", index_col=0)
df["model"] = [re.sub(r"_seed\d+$", "", i) for i in df.index]

order = ["baseline_mean", "baseline_median", "baseline_ridge", "baseline_random_forest",
         "baseline_hist_gradient_boosting", "mlp", "cnn_bilstm", "cnn", "cnn_cellline"]
labels = {"baseline_mean": "Mean predictor", "baseline_median": "Median predictor",
          "baseline_ridge": "Ridge", "baseline_random_forest": "Random forest",
          "baseline_hist_gradient_boosting": "Gradient boosting", "mlp": "MLP",
          "cnn_bilstm": "CNN-BiLSTM", "cnn": "CNN (final)", "cnn_cellline": "CNN + cell line"}
colors = ["#8c8c8c"] * 5 + ["#4c78a8", "#4c78a8", "#e45756", "#4c78a8"]
metrics = ["RMSE", "R2", "Pearson", "Spearman"]
titles = {"RMSE": "RMSE (lower is better)", "R2": "R² (higher is better)",
          "Pearson": "Pearson (higher is better)", "Spearman": "Spearman (higher is better)"}

g = df.groupby("model")[metrics]
mean = g.mean().reindex(order)
std = g.std().reindex(order).fillna(0)        # baselines are single runs -> no error bar

fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
y = list(range(len(order)))
for ax, m in zip(axes, metrics):
    for yi, name, c in zip(y, order, colors):
        v = mean.loc[name, m]
        if pd.isna(v):
            ax.text(0.5, yi, "n/a", va="center", ha="center", fontsize=8, color="gray",
                    transform=ax.get_yaxis_transform())
            continue
        ax.errorbar(v, yi, xerr=std.loc[name, m], fmt="o", color=c, capsize=3)
    ax.set_title(titles[m], fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))        # at most about 4 ticks per panel
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f" if m == "RMSE" else "%.2f"))
    ax.tick_params(axis="x", labelsize=8)
axes[0].set_yticks(y)
axes[0].set_yticklabels([labels[o] for o in order])
axes[0].invert_yaxis()
fig.suptitle("Test-set performance: mean ± std over 5 seeds (baselines: single fit)", fontsize=11)
fig.tight_layout(w_pad=2.0)
fig.savefig("results/figures/model_comparison_test.png", dpi=150)
print("saved results/figures/model_comparison_test.png")