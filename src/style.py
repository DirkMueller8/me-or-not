"""Shared matplotlib style so every article figure looks like part of one set."""
import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # fixed order: blue, orange, aqua, violet
BAD = "#ec4647"
GOOD = "#008a17"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "font.size": 10, "font.family": "DejaVu Sans",
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, name):
    from config import CFG
    CFG.fig_dir.mkdir(parents=True, exist_ok=True)
    path = CFG.fig_dir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path}")
