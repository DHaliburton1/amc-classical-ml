"""Plot style and reusable figure helpers (static PNGs for the report).

Color rules used throughout:
  * models / feature sets get categorical colors in a fixed order (never cycled);
  * more than ~5 lines (e.g. 11 modulation classes) -> heatmap or small multiples;
  * magnitudes (accuracy, confusion rates) use one sequential blue ramp;
  * signed values (correlations) use a blue <-> red diverging map with a gray midpoint.
Every figure also writes the numbers behind it to a CSV next to the PNG.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
               "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                 "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef",
                                                         "#f39a9a", "#b8282a"])

MODEL_ORDER = ["dt", "rf", "hgb", "svm", "lda"]


def model_color(key: str) -> str:
    return CATEGORICAL[MODEL_ORDER.index(key) % len(CATEGORICAL)] if key in MODEL_ORDER \
        else CATEGORICAL[-1]


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titleweight": "bold",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 4,
    })


def save(fig, path: Path, data: pd.DataFrame | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    if data is not None:
        data.to_csv(path.with_suffix(".csv"), index=True)


def lines_vs_snr(curves: dict, snrs, title: str, path: Path, colors: dict | None = None,
                 ylabel: str = "Accuracy", ci: dict | None = None, ylim=(0, 1.0),
                 label_names: dict | None = None):
    """One line per entry of `curves` (<= 8). Legend + direct end labels."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ends = []
    for i, (k, y) in enumerate(curves.items()):
        c = (colors or {}).get(k, CATEGORICAL[i % len(CATEGORICAL)])
        name = (label_names or {}).get(k, k)
        ax.plot(snrs, y, marker="o", color=c, label=name)
        if ci and k in ci:
            lo, hi = ci[k]
            ax.fill_between(snrs, lo, hi, color=c, alpha=0.15, linewidth=0)
        ends.append([float(y[-1]), name, c])
    if ylim:
        ax.set_ylim(*ylim)
    # direct end labels, pushed apart so they never overlap
    y0, y1 = ax.get_ylim()
    gap = 0.055 * (y1 - y0)
    ends.sort(key=lambda e: e[0])
    pos = [e[0] for e in ends]
    for j in range(1, len(pos)):
        pos[j] = max(pos[j], pos[j - 1] + gap)
    overflow = pos[-1] - (y1 - gap / 2) if pos else 0
    if overflow > 0:
        pos = [p - overflow for p in pos]
    for (yv, name, c), p in zip(ends, pos):
        ax.annotate(name, (snrs[-1], yv), xytext=(snrs[-1] + 0.04 * (snrs[-1] - snrs[0]), p),
                    textcoords="data", va="center", fontsize=8, color=TEXT,
                    arrowprops={"arrowstyle": "-", "color": c, "lw": 0.8}, annotation_clip=False)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(snrs[::2])
    ax.legend(loc="upper left", fontsize=8)
    save(fig, path, pd.DataFrame(curves, index=pd.Index(snrs, name="snr_db")))


def heatmap(mat: np.ndarray, rows, cols, title: str, path: Path, cmap=None, vmin=0.0,
            vmax=1.0, fmt: str | None = ".2f", xlabel="", ylabel="", cbar_label="",
            figsize=None, annotate_min: float | None = None):
    rows, cols = list(rows), list(cols)
    figsize = figsize or (max(5, 0.45 * len(cols) + 2), max(3.5, 0.35 * len(rows) + 1.5))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat, cmap=cmap or SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=90 if len(cols) > 12 else 45,
                  ha="center" if len(cols) > 12 else "right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if fmt and mat.size <= 400:
        rng = (vmax - vmin) if vmax is not None and vmin is not None else 1
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isfinite(v) or (annotate_min is not None and abs(v) < annotate_min):
                    continue
                dark = (v - (vmin or 0)) / (rng or 1) > 0.55
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.5,
                        color="white" if dark else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save(fig, path, pd.DataFrame(mat, index=rows, columns=cols))


def confusion(cm_norm: np.ndarray, classes, title: str, path: Path):
    heatmap(cm_norm, classes, classes, title, path, fmt=".2f", xlabel="Predicted",
            ylabel="True", cbar_label="Fraction of true class", figsize=(6.2, 5.2),
            annotate_min=0.01)


def bar_h(values: pd.Series, title: str, path: Path, err: pd.Series | None = None,
          xlabel: str = "", color: str = CATEGORICAL[0], fmt: str = ".3f", xlim=None):
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(6.0, max(2.5, 0.32 * len(values) + 1)))
    e = err.reindex(values.index) if err is not None else None
    ax.barh(range(len(values)), values.values, xerr=e.values if e is not None else None,
            color=color, height=0.7, error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(range(len(values)), values.index)
    for i, v in enumerate(values.values):
        ax.text(v, i, f" {format(v, fmt)}", va="center", fontsize=7.5, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    if xlim:
        ax.set_xlim(*xlim)
    data = pd.DataFrame({"value": values})
    if e is not None:
        data["err"] = e
    save(fig, path, data)


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96):
    """95% Wilson interval for a binomial proportion (accuracy per SNR)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / np.maximum(n, 1)
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - half, center + half
