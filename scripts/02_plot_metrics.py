"""AUC by feature set and split, with standard-deviation error bars."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
C = pd.read_csv(ROOT / "results" / "classification_metrics.csv")

splits = ["random", "family"]
split_label = {"random": "Random split", "family": "Family held-out"}
feats = ["esm2_embeddings", "aa_composition"]
feat_label = {"esm2_embeddings": "ESM-2 embeddings", "aa_composition": "AA composition"}
colors = {"esm2_embeddings": "#2b6cb0", "aa_composition": "#a0aec0"}

fig, ax = plt.subplots(figsize=(7.5, 4.8))
x = np.arange(len(splits))
width = 0.36
for k, feat in enumerate(feats):
    vals, errs = [], []
    for s in splits:
        r = C[(C.features == feat) & (C.split == s)].iloc[0]
        vals.append(r["mean_auc"]); errs.append(r["sd_auc"])
    bars = ax.bar(x + (k - 0.5) * width, vals, width, yerr=errs, capsize=4,
                  label=feat_label[feat], color=colors[feat])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
ax.axhline(0.5, ls=":", color="#999", lw=1)
ax.text(len(splits) - 0.5, 0.515, "chance", ha="right", va="bottom",
        fontsize=8, color="#999")
ax.set_xticks(x)
ax.set_xticklabels([split_label[s] for s in splits])
ax.set_ylabel("Enzyme-vs-non-enzyme AUC")
ax.set_ylim(0.4, 1.0)
ax.set_title("Protein language-model embeddings vs amino-acid composition")
ax.legend(frameon=False, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "results" / "esm_vs_composition_auc.png", dpi=130)
print("Wrote results/esm_vs_composition_auc.png")
