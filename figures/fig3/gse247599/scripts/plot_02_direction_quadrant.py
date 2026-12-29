from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from figure_common import (
    DATASET,
    FIGURE_DIR,
    TARGET,
    export_figure,
    load_metrics,
    load_source_data,
    p_text,
    write_qa,
)


COLORS = {
    "consistent": "#2B6EA6",
    "discordant": "#C44E52",
    "neutral": "#7A7A7A",
    "text": "#262626",
}


def nice_symmetric_limit(values: np.ndarray, quantile: float = 0.997) -> float:
    """Use the same symmetric-axis rule as the GSE208240 quadrant figures."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    limit = float(np.quantile(np.abs(values), quantile))
    if limit <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(limit))
    return math.ceil(limit / magnitude * 2) / 2 * magnitude


def main() -> None:
    df = load_source_data()
    metrics = load_metrics(df)
    x = df["real_delta"].to_numpy(float)
    y = df["predicted_delta"].to_numpy(float)
    informative = df["direction_informative"].astype(bool).to_numpy()
    same = df["direction_consistent"].astype(bool).to_numpy() & informative
    discordant = (~same) & informative
    neutral = ~informative
    top100 = df["observed_top100"].astype(bool).to_numpy()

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

    # Preserve the GSE208240 symmetric-axis style while ensuring that every
    # highlighted Top-100 point remains visible for this dataset.
    xlim = max(
        nice_symmetric_limit(x),
        nice_symmetric_limit(x[top100], quantile=1.0),
    )
    ylim = max(
        nice_symmetric_limit(y),
        nice_symmetric_limit(y[top100], quantile=1.0),
    )
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("Observed Δ mean log-normalized expression")
    ax.set_ylabel("Predicted Δ mean log-normalized expression")
    ax.set_title(f"{TARGET} knockdown | {DATASET}", loc="left", weight="bold", pad=5)

    stats_text = (
        f"Pearson r = {float(metrics['pearson_r']):.3f}\n"
        f"P {p_text(float(metrics['pearson_p']))}\n"
        f"All genes = {100 * float(metrics['all_direction_agreement']):.1f}%\n"
        f"Top 100 = {100 * float(metrics['top100_direction_agreement']):.0f}%"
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
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": "#BDBDBD",
            "lw": 0.55,
            "alpha": 0.94,
        },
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

    files = export_figure(
        fig, FIGURE_DIR / "Fig_GSE247599_NFKBIA_GCN_diff_direction_quadrant"
    )
    write_qa(metrics, files)


if __name__ == "__main__":
    main()
