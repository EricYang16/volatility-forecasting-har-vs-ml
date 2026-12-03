"""Figure for the README: out-of-sample QLIKE of each model on SPY (lower is better), validation vs holdout, horizons 1 and 5 days. Reads build/vol/final_*_SPY.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
models = ["naive", "ewma", "gjr", "har", "harx", "ridge", "lgbm", "harx_lgbm"]
labels = ["Naive\nRV", "EWMA", "GJR-\nGARCH", "HAR", "HAR-X", "Ridge", "LightGBM", "HAR-X +\nLightGBM"]
colors = {"validation": "#9ecae1", "holdout": "#08519c"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
for ax, h in zip(axes, ("1", "5")):
    x = np.arange(len(models)); w = 0.38
    for i, stage in enumerate(("validation", "holdout")):
        d = json.loads((ROOT / f"build/vol/final_{stage}_SPY.json").read_text())
        v = [d["horizons"][h]["losses"][m]["qlike"] for m in models]
        ax.bar(x + (i - 0.5) * w, v, w, label={"validation": "Validation 2018-21", "holdout": "Holdout 2022-26"}[stage], color=colors[stage])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(f"{h}-day-ahead volatility forecast (SPY)", fontsize=10)
    ax.set_ylabel("QLIKE loss (lower is better)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
out = ROOT / "docs"; out.mkdir(exist_ok=True)
fig.savefig(out / "qlike_spy.png", dpi=150)
print("saved", out / "qlike_spy.png")
