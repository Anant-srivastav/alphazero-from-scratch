"""Plot the training log: losses and how self-play games change over time.

    python3 plot_log.py --run runs/main      # writes assets/training.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/main")
args = ap.parse_args()

rows = [json.loads(line) for line in open(Path(args.run) / "log.jsonl")]
it = [r["iteration"] for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].plot(it, [r["policy_loss"] for r in rows], color="#1f6feb")
axes[0].set_title("Policy loss (cross-entropy)")
axes[1].plot(it, [r["value_loss"] for r in rows], color="#d1242f")
axes[1].set_title("Value loss (mean squared error)")
axes[2].plot(it, [r["mean_length"] for r in rows], color="#444", label="mean game length (stones)")
ax2 = axes[2].twinx()
ax2.plot(it, [100 * r["draws"] for r in rows], color="#bf8700", label="draws (%)")
ax2.set_ylim(0, 100)
ax2.spines["top"].set_visible(False)
axes[2].set_title("Self-play games")
lines = axes[2].get_lines() + ax2.get_lines()
axes[2].legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")
for ax in axes:
    ax.set_xlabel("training iteration")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path("assets").mkdir(exist_ok=True)
fig.savefig("assets/training.png", dpi=150)
