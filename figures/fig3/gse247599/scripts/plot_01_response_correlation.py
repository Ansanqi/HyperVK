from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from figure_common import (
    COLORS,
    DATASET,
    FIGURE_DIR,
    MODEL,
    TARGET,
    add_header,
    data_limits,
    export_figure,
    load_metrics,
    load_source_data,
    p_text,
    write_qa,
)


def main() -> None:
    df = load_source_data()
    metrics = load_metrics(df)
    x = df["real_delta"].to_numpy(float)
    y = df["predicted_delta"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(3.55, 3.55))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.17, top=0.79)
    add_header(
        fig,
        f"{TARGET} knockdown | predicted versus observed",
        f"{DATASET} | {MODEL} | each point is one response gene",
    )

    ax.scatter(
        x,
        y,
        s=5.5,
        color="#67A9CF",
        alpha=0.34,
        linewidths=0,
        rasterized=False,
        label="Response genes",
    )

    slope, intercept = np.polyfit(x, y, 1)
    xlim = data_limits(x)
    ylim = data_limits(y)
    xx = np.linspace(xlim[0], xlim[1], 200)
    ax.plot(xx, slope * xx + intercept, color=COLORS["fit"], lw=1.15, label="Linear fit")
    ax.axhline(0, color="#8C8C8C", lw=0.6, ls="--", zorder=0)
    ax.axvline(0, color="#8C8C8C", lw=0.6, ls="--", zorder=0)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Observed pseudobulk Δ")
    ax.set_ylabel("Predicted pseudobulk Δ")
    ax.grid(True, color=COLORS["grid"], lw=0.45, zorder=0)

    stats_text = (
        f"Pearson r = {metrics['pearson_r']:.3f}\n"
        f"P {p_text(float(metrics['pearson_p']))}\n"
        f"Spearman ρ = {metrics['spearman_rho']:.3f}\n"
        f"Linear-fit R² = {metrics['linear_fit_r2']:.3f}\n"
        f"n = {metrics['n_genes']:,} genes"
    )
    ax.text(
        0.97, 0.97, stats_text, transform=ax.transAxes, ha="right", va="top",
        fontsize=6.5, color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BDBDBD", lw=0.7, alpha=0.94),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.20), ncol=1, handletextpad=0.5)

    files = export_figure(
        fig, FIGURE_DIR / "Fig_GSE247599_NFKBIA_GCN_diff_response_correlation"
    )
    write_qa(metrics, files)


if __name__ == "__main__":
    main()

