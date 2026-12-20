"""One figure style for every ML2G chart (matplotlib, 300 dpi)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"
# categorical slots in fixed order (validated: all-pairs CVD dE >= 9.2 for the first three)
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
STAGE_COLORS = {"original": "#2a78d6", "preprocessed": "#eb6834"}
SINGLE = "#2a78d6"
DPI = 300


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
        "lines.linewidth": 2,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
