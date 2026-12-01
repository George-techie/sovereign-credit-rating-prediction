"""
plot_sentiment_events.py
------------------------
Figure of tone around dated S&P actions, from results/sentiment_events/event_time.csv
(written by scripts/run_sentiment_events.py). Writes event_time.png next to it
and a copy for the paper in paper/figures/. Run from the repository root:
    python scripts/plot_sentiment_events.py
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SRC = Path("results/sentiment_events/event_time.csv")
OUT = Path("results/sentiment_events/event_time.png")
PAPER = Path("paper/figures/event_time.png")
PANELS = [("news", "News tone (GDELT)"), ("speech", "Central-bank speech tone (FinBERT)")]
SERIES = [("negative_action", "Downgrade or negative outlook", "#b2182b"),
          ("positive_action", "Upgrade or positive outlook", "#2166ac")]


def main():
    profile = pd.read_csv(SRC)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, (source, title) in zip(axes, PANELS):
        for event, label, colour in SERIES:
            rows = profile[(profile["source"] == source) & (profile["event"] == event)]
            if rows.empty:
                continue
            n, c = int(rows["events"].iloc[0]), int(rows["countries"].iloc[0])
            ax.plot(rows["offset"], rows["difference"], color=colour, marker="o", ms=3,
                    label=f"{label} ({n} actions, {c} countries)")
            ax.fill_between(rows["offset"], rows["low_90"], rows["high_90"], color=colour,
                            alpha=0.15, linewidth=0)
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Months relative to the S&P action")
        ax.legend(fontsize=7, loc="lower left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Tone minus quiet-month baseline")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT, PAPER)
    print(f"wrote {OUT} and {PAPER}")


if __name__ == "__main__":
    main()
