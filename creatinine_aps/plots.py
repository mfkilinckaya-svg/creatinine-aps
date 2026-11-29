"""Static figures for the manuscript (matplotlib, print-ready PNG + PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical slots in fixed order (validated default palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def agreement_vs_urel(curves_by_analysis: dict, grid_pct: np.ndarray, out: Path,
                      targets=(0.90, 0.95, 0.99), name="fig1_agreement_vs_urel", xmax=15,
                      title: str | None = None, ymin: float = 60):
    """Overall agreement (mean of seeds, 2.5-97.5% band) against u_rel, one line per analysis."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (label, curves) in enumerate(curves_by_analysis.items()):
        c = curves["overall"] * 100
        m = c.mean(axis=0)
        lo, hi = np.percentile(c, [2.5, 97.5], axis=0)
        col = SERIES[i % len(SERIES)]
        ax.fill_between(grid_pct, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(grid_pct, m, color=col, label=label)
    for t, lab in zip(targets, ("minimum", "desirable", "optimum")):
        ax.axhline(t * 100, color=INK2, lw=0.8, ls="--")
        ax.text(xmax * 0.99, t * 100, f"{lab} ({t:.0%})", fontsize=7.5, color=INK2, va="center",
                ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, 100.5)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("Relative standard measurement uncertainty of creatinine, u_rel (%)")
    ax.set_ylabel("Overall classification agreement (%)")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, out, name)


def bias_cv_heatmap(grid: pd.DataFrame, analysis: str, out: Path, name: str,
                    profiles: pd.DataFrame | None = None):
    """Overall agreement over the bias x CV grid, with 90/95/99% contours."""
    g = grid[grid["analysis"] == analysis]
    piv = g.pivot(index="bias_pct", columns="cv_pct", values="overall") * 100
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    x, y = piv.columns.to_numpy(), piv.index.to_numpy()
    vmin = min(90.0, np.floor(np.nanmin(piv.to_numpy()) / 5) * 5)
    im = ax.pcolormesh(x, y, piv.to_numpy(), cmap=BLUE_RAMP, vmin=vmin, vmax=100, shading="nearest")
    cs = ax.contour(x, y, piv.to_numpy(), levels=[90, 95, 99], colors=INK, linewidths=1)
    ax.clabel(cs, fmt="%d%%", fontsize=7.5)
    ax.grid(False)
    if profiles is not None:
        for i, r in profiles.iterrows():
            ax.scatter(r["cv_pct"], r["bias_pct"], s=40, color=SERIES[1 + i % 3],
                       edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(r["label"], (r["cv_pct"], r["bias_pct"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=7.5, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Overall agreement (%)")
    ax.set_xlabel("CV (%)")
    ax.set_ylabel("Bias (%)")
    ax.set_title(analysis, fontsize=9, color=INK, loc="left")
    _save(fig, out, name)


def conditional_curves(df: pd.DataFrame, out: Path, name: str, title: str):
    """P(misclassification) against the true value, one line per scenario label."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (lab, g) in enumerate(df.groupby("label", sort=False)):
        ax.plot(g["true_value"], g["p_misclass"] * 100, color=SERIES[i % len(SERIES)], label=lab)
    thr = df["threshold"].iloc[0]
    ax.axvline(thr, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel(f"True value ({df['unit'].iloc[0]})")
    ax.set_ylabel("Probability of misclassification (%)")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_ylim(0, 101)
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, out, name)
