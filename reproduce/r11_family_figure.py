#!/usr/bin/env python3
"""Render Figure 2 (family-wide energy blindness) from family_experiment.json."""
import json
import numpy as np
import matplotlib.pyplot as plt

d = json.load(open("family_experiment.json"))
gains, energy = d["gains"], d["energy"]
labels = {"L1": r"$L_1$ (studied detector)", "L2": r"$L_2$", "Linf": r"$L_\infty$",
          "raw-energy": "un-normalized energy channel"}
colors = {"L1": "#1f6feb", "L2": "#8250df", "Linf": "#2da44e", "raw-energy": "#B00020"}
off = {"L1": -0.10, "L2": 0.0, "Linf": 0.10}

fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = np.arange(len(gains))
for k in ["L1", "L2", "Linf"]:
    ax.plot(x + off[k], energy[k], "o", ms=6, color=colors[k], label=labels[k])
ax.plot(x, energy["raw-energy"], "s-", lw=1.8, color=colors["raw-energy"], label=labels["raw-energy"])
ax.axhline(0.5, ls=":", color="grey", lw=1)
ax.set_xticks(x); ax.set_xticklabels([f"x{g}" for g in gains])
ax.set_xlabel("pure-energy fault: power gain (spectral shape held fixed)")
ax.set_ylabel("Detection ROC-AUC"); ax.set_ylim(0.44, 1.04)
ax.legend(frameon=False, fontsize=8, loc="center right")
fig.savefig("fig_family_blindness.png", dpi=300, bbox_inches="tight")
print("wrote fig_family_blindness.png")
