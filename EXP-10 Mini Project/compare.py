"""After training both models: python compare.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
names = {"gru": "GRU + attention", "transformer": "Transformer"}
table = pd.DataFrame([json.loads((root / m / "test_metrics.json").read_text()) for m in names])
table["model"] = table.model.map(names)
table.to_csv(root / "comparison.csv", index=False)
print(table.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, metric in zip(axes, ["BLEU", "chrF", "TER"]):
    bars = ax.bar(table.model, table[metric], color=["#2a6f97", "#e07a2f"])
    ax.bar_label(bars, fmt="%.2f")
    ax.set_title(metric + (" (lower is better)" if metric == "TER" else " (higher is better)"))
    ax.margins(y=0.12)
plt.tight_layout()
plt.savefig(root / "comparison.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for key, name in names.items():
    h = pd.read_csv(root / key / "history.csv")
    for ax, col in zip(axes, ["train_loss", "valid_loss", "chrF"]):
        ax.plot(h.epoch, h[col], label=name)
for ax, title in zip(axes, ["Training loss", "Validation loss", "Validation chrF"]):
    ax.set(title=title, xlabel="Epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(root / "training_curves.png", dpi=150)
