from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# Editable text in SVG/PDF is a hard requirement for this figure package.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source_data"
FIGURE_DIR = ROOT / "figures"
QA_DIR = ROOT / "qa"

VALIDATION_CSV = SOURCE_DIR / "validation_metrics.csv"

DATASET = "GSE208240"
MODEL = "GCN_diff"
HIGHLIGHT_GENES = ["CHD7", "SIRT1", "XBP1", "F2RL1", "BST2", "IFIH1", "NFKBIA"]
GENES = [
    "IFIH1",
    "XBP1",
    "NFKBIA",
    "BRD2",
    "DDX58",
    "ATF4",
    "CDK6",
    "F2RL1",
    "RELB",
    "STAT2",
    "BST2",
    "SMAD3",
    "SREBF2",
    "NRIP1",
    "CHD7",
    "CHEK2",
    "DHX33",
    "IRF9",
    "SREBF1",
    "SIRT1",
    "EIF2AK3",
]

COLORS = {
    "consistent": "#2B6EA6",
    "consistent_light": "#9ECAE1",
    "discordant": "#C44E52",
    "discordant_light": "#F3C6C4",
    "neutral": "#7A7A7A",
    "grid": "#D8D8D8",
    "text": "#262626",
    "top100": "#0F4D92",
    "global": "#A8CBE3",
}


def ensure_dirs() -> None:
    for path in (SOURCE_DIR, FIGURE_DIR, QA_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_validation_summary() -> pd.DataFrame:
    """Load and de-duplicate the requested GSE208240/GCN_diff metrics."""
    df = pd.read_csv(VALIDATION_CSV)
    df = df.loc[
        (df["dataset"] == DATASET)
        & (df["model"] == MODEL)
        & (df["target_gene"].isin(GENES))
    ].copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = (
        df.sort_values("created_at")
        .drop_duplicates(["dataset", "target_gene", "model"], keep="last")
        .set_index("target_gene")
        .loc[GENES]
        .reset_index()
    )
    return df


def aligned_csv(gene: str) -> Path:
    return SOURCE_DIR / f"GSE208240_{gene}_GCN_diff_direction_source.csv.gz"


def export_figure(fig: plt.Figure, stem: Path, dpi: int = 600) -> list[Path]:
    """Export one figure as editable SVG, vector PDF, and PNG preview."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix, kwargs in (
        (".svg", {}),
        (".pdf", {}),
        (".png", {"dpi": dpi}),
    ):
        out = stem.with_suffix(suffix)
        fig.savefig(out, **kwargs)
        outputs.append(out)
    plt.close(fig)
    return outputs


def recompute_metrics(df: pd.DataFrame) -> dict[str, float]:
    valid = df[["observed_delta", "predicted_delta"]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    x = valid["observed_delta"].to_numpy(float)
    y = valid["predicted_delta"].to_numpy(float)
    informative = (x != 0) & (y != 0)
    direction = np.sign(x) == np.sign(y)
    top_real = np.argsort(np.abs(x))[-100:]
    top_pred = np.argsort(np.abs(y))[-100:]
    return {
        "n_genes": int(len(valid)),
        "pearson": float(stats.pearsonr(x, y).statistic),
        "spearman": float(stats.spearmanr(x, y).statistic),
        "direction_agreement": float(direction[informative].mean()),
        "top100_direction_agreement": float(direction[top_real].mean()),
        "top100_recall": float(len(set(top_real) & set(top_pred)) / 100.0),
    }


def _nice_symmetric_limit(values: np.ndarray, quantile: float = 0.997) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    limit = float(np.quantile(np.abs(values), quantile))
    if limit <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(limit))
    return math.ceil(limit / magnitude * 2) / 2 * magnitude


def format_p_value(p_value: float) -> str:
    """Format a two-sided correlation P value for compact figure annotations."""
    p_value = float(p_value)
    if not np.isfinite(p_value):
        return "= NA"
    if p_value < 1e-99:
        return "< 1e-99"
    if p_value < 0.001:
        return f"= {p_value:.1e}"
    return f"= {p_value:.3f}"


def plot_gene_quadrant(gene: str) -> list[Path]:
    """Draw one KO-specific direction-concordance scatter figure."""
    ensure_dirs()
    source = aligned_csv(gene)
    if not source.exists():
        raise FileNotFoundError(
            f"Missing {source}. Run prepare_source_data.py before plotting."
        )
    df = pd.read_csv(source)
    summary = load_validation_summary().set_index("target_gene").loc[gene]

    x = df["observed_delta"].to_numpy(float)
    y = df["predicted_delta"].to_numpy(float)
    informative = df["direction_informative"].astype(bool).to_numpy()
    same = df["direction_consistent"].astype(bool).to_numpy() & informative
    discordant = (~same) & informative
    neutral = ~informative
    top100 = df["observed_top100"].astype(bool).to_numpy()
    pearson = stats.pearsonr(x, y)

    fig, ax = plt.subplots(figsize=(3.5, 3.35))
    ax.scatter(
        x[neutral],
        y[neutral],
        s=4,
        c="#BDBDBD",
        alpha=0.20,
        linewidths=0,
        rasterized=False,
        label="Zero observed Δ (not scored)",
    )
    ax.scatter(
        x[discordant],
        y[discordant],
        s=5,
        c=COLORS["discordant"],
        alpha=0.28,
        linewidths=0,
        rasterized=False,
        label="Discordant direction",
    )
    ax.scatter(
        x[same],
        y[same],
        s=5,
        c=COLORS["consistent"],
        alpha=0.24,
        linewidths=0,
        rasterized=False,
        label="Concordant direction",
    )
    ax.scatter(
        x[top100],
        y[top100],
        s=15,
        facecolors="none",
        edgecolors=COLORS["text"],
        linewidths=0.45,
        alpha=0.9,
        label="Top 100 observed changes",
    )

    ax.axhline(0, color=COLORS["neutral"], lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.axvline(0, color=COLORS["neutral"], lw=0.7, ls=(0, (2, 2)), zorder=0)

    xlim = _nice_symmetric_limit(x)
    ylim = _nice_symmetric_limit(y)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("Observed Δ mean log-normalized expression")
    ax.set_ylabel("Predicted Δ mean log-normalized expression")
    ax.set_title(f"{gene} knockdown | {DATASET}", loc="left", weight="bold", pad=5)

    stats_text = (
        f"Pearson r = {float(summary['Validation_Delta_Pearson']):.3f}\n"
        f"P {format_p_value(pearson.pvalue)}\n"
        f"All genes = {100 * float(summary['Validation_Direction_Agreement']):.1f}%\n"
        f"Top 100 = {100 * float(summary['Validation_Top100_Direction_Agreement']):.0f}%"
    )
    ax.text(
        0.98,
        0.98,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color=COLORS["text"],
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#BDBDBD", "lw": 0.55, "alpha": 0.94},
    )
    ax.tick_params(labelsize=6.5, length=2.5)
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 1, 3, 0]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        bbox_to_anchor=(0.0, -0.19),
        ncol=1,
        fontsize=6,
        handletextpad=0.4,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.20, right=0.92, top=0.90, bottom=0.30)

    stem = FIGURE_DIR / f"Fig_{gene}_direction_quadrant_GSE208240_GCN_diff"
    return export_figure(fig, stem)


def plot_gene_correlation(gene: str) -> list[Path]:
    """Draw the standard observed-versus-predicted scatter for one KO target."""
    ensure_dirs()
    source = aligned_csv(gene)
    if not source.exists():
        raise FileNotFoundError(
            f"Missing {source}. Run prepare_source_data.py before plotting."
        )
    df = pd.read_csv(source)
    x = df["observed_delta"].to_numpy(float)
    y = df["predicted_delta"].to_numpy(float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    fit_r2 = float(pearson.statistic**2)

    x_pad = max(0.02, 0.05 * (x.max() - x.min()))
    y_pad = max(0.05, 0.04 * (y.max() - y.min()))
    xlim = (float(x.min() - x_pad), float(x.max() + x_pad))
    ylim = (max(0.0, float(y.min() - y_pad)), float(y.max() + y_pad))
    grid = np.linspace(xlim[0], xlim[1], 300)

    fig, ax = plt.subplots(figsize=(3.5, 3.25))
    ax.scatter(
        x,
        y,
        s=5,
        c="#6BAED6",
        alpha=0.28,
        linewidths=0,
        rasterized=False,
    )
    ax.plot(
        grid,
        slope * grid + intercept,
        color=COLORS["top100"],
        lw=1.25,
        label="Linear regression",
        zorder=3,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Observed pseudobulk Δ")
    ax.set_ylabel("Predicted pseudobulk Δ")
    ax.set_title(
        f"{gene} knockdown | predicted versus observed",
        loc="left",
        weight="bold",
        fontsize=8.0,
        pad=14,
    )
    ax.text(
        0,
        1.02,
        f"{DATASET} | {MODEL} | each point is one response gene",
        transform=ax.transAxes,
        fontsize=6.1,
        color=COLORS["neutral"],
        va="bottom",
    )
    ax.text(
        0.97,
        0.96,
        (
            f"Pearson r = {pearson.statistic:.3f}\n"
            f"P {format_p_value(pearson.pvalue)}\n"
            f"Spearman ρ = {spearman.statistic:.3f}\n"
            f"Linear-fit R² = {fit_r2:.3f}\n"
            f"n = {len(x):,} genes"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#BDBDBD", "lw": 0.55, "alpha": 0.94},
    )
    ax.grid(True, color="#E2E2E2", lw=0.5, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, length=2.5)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.18),
        fontsize=6.2,
        handlelength=1.8,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.19, right=0.95, top=0.86, bottom=0.25)

    stem = FIGURE_DIR / f"Fig_{gene}_prediction_experiment_correlation_GSE208240_GCN_diff"
    return export_figure(fig, stem)


def plot_summary() -> list[Path]:
    """Draw the selected-target direction-consistency summary."""
    ensure_dirs()
    df = load_validation_summary().copy()
    selected_genes = [
        "IFIH1",
        "CHD7",
        "SIRT1",
        "XBP1",
        "BST2",
        "NRIP1",
        "F2RL1",
        "NFKBIA",
        "DDX58",
        "BRD2",
        "SREBF2",
        "EIF2AK3",
        "CDK6",
        "DHX33",
    ]
    df = df.loc[df["target_gene"].isin(selected_genes)].copy()
    missing = sorted(set(selected_genes) - set(df["target_gene"]))
    if missing:
        raise ValueError(f"Selected summary genes missing from validation data: {missing}")
    df["global_pct"] = 100 * df["Validation_Direction_Agreement"].astype(float)
    df["top100_pct"] = 100 * df["Validation_Top100_Direction_Agreement"].astype(float)
    df["pearson"] = df["Validation_Delta_Pearson"].astype(float)
    df.to_csv(SOURCE_DIR / "GSE208240_GCN_diff_direction_summary.csv", index=False)

    # Sort by the principal endpoint while retaining gene identity.
    df = df.sort_values(["top100_pct", "global_pct"], ascending=True)
    y = np.arange(len(df))
    h = 0.31

    fig_height = max(3.05, 0.25 * len(df) + 1.4)
    fig, ax = plt.subplots(figsize=(3.75, fig_height))
    ax.barh(
        y + h / 2,
        df["top100_pct"],
        height=h,
        color=COLORS["top100"],
        label="Top 100 genes",
    )
    ax.barh(
        y - h / 2,
        df["global_pct"],
        height=h,
        color=COLORS["global"],
        label="All measured genes",
    )
    for yi, top, glob in zip(y, df["top100_pct"], df["global_pct"]):
        ax.text(top + 1.0, yi + h / 2, f"{top:.0f}%", va="center", fontsize=6.5, color=COLORS["top100"])
        ax.text(glob + 1.0, yi - h / 2, f"{glob:.1f}%", va="center", fontsize=6.5, color="#4E7692")

    ax.axvline(50, color=COLORS["neutral"], lw=0.7, ls=(0, (2, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels(df["target_gene"], fontstyle="italic")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Direction concordance (%)")
    fig.suptitle(
        "Predicted and observed directions agree",
        x=0.22,
        y=0.965,
        ha="left",
        weight="bold",
        fontsize=8.0,
    )
    fig.text(
        0.22,
        0.902,
        f"{DATASET} | {MODEL} | pseudobulk validation",
        fontsize=6.5,
        color=COLORS["neutral"],
        ha="left",
        va="bottom",
    )
    ax.xaxis.grid(True, color=COLORS["grid"], lw=0.55, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.7, length=2.5)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=2,
        fontsize=6.3,
        handlelength=1.5,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.22, right=0.94, top=0.84, bottom=0.25)

    stem = FIGURE_DIR / "Fig_direction_consistency_summary_GSE208240_GCN_diff"
    return export_figure(fig, stem)

