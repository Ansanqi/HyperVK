# -*- coding: utf-8 -*-
"""
TLR2 direction-consistency figures, redrawn in the GSE208240
direction-consistency package style (run_all.py / figure_common.py):

  - plot_gene_quadrant     -> Fig_TLR2_direction_quadrant_GSE229190_HGNN_diff
  - plot_gene_correlation  -> Fig_TLR2_prediction_experiment_correlation_GSE229190_HGNN_diff

Style is replicated from that package: same rcParams (Arial, svg/pdf editable
text), same COLORS, same _nice_symmetric_limit symmetric axes, same left-aligned
bold titles, same stats boxes, same legend order/margins, and the same export set
(editable SVG + vector PDF + 600-dpi PNG; no TIFF, no tight bbox).

Data: reuses the pooled observed/predicted pseudobulk deltas already computed for
the plot_01 figure (GSE229190_TLR2_HGNN_diff_response_source.csv.gz), which were
derived from the RAW h5ad (observed) and the HGNN-Diff predicted h5ad.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SOURCE = Path(__file__).resolve().parent / "source_data" / "GSE229190_TLR2_HGNN_diff_response_source.csv.gz"
FIG_DIR = Path(__file__).resolve().parent / "figures"

GENE = "TLR2"
DATASET = "GSE229190"
MODEL = "HGNN_diff"

# ---- style block copied from GSE208240 figure_common.py ----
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


def export_figure(fig: plt.Figure, stem: Path, dpi: int = 600) -> list[Path]:
    """Editable SVG, vector PDF, and PNG preview (matches GSE208240 export set)."""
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


def _nice_symmetric_limit(values: np.ndarray, quantile: float = 0.997) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    limit = float(np.quantile(np.abs(values), quantile))
    if limit <= 0:
        return 1.0
    magnitude = 10 ** np.floor(np.log10(limit))
    return np.ceil(limit / magnitude * 2) / 2 * magnitude


def format_p_value(p: float) -> str:
    """Uniform P-value label: 'P < 1e-300' / 'P = 3.4e-52' / 'P = 0.021'.

    Every stats box uses this helper so the two figures report P identically.
    """
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "P = n/a"
    if not np.isfinite(p) or p < 0:
        return "P = n/a"
    if p == 0.0 or p < 1e-300:
        return "P < 1e-300"
    if p < 1e-3:
        exponent = int(np.floor(np.log10(p)))
        return f"P = {p / 10.0 ** exponent:.1f}e{exponent}"
    return f"P = {p:.3f}"


def compute_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    """Same metric definitions as GSE208240 recompute_metrics (+ P values)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    informative = (x != 0) & (y != 0)
    direction = np.sign(x) == np.sign(y)
    top_real = np.argsort(np.abs(x))[-100:]
    top_pred = np.argsort(np.abs(y))[-100:]
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    return {
        "n_genes": int(len(x)),
        "pearson": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "direction_agreement": float(direction[informative].mean()),
        "top100_direction_agreement": float(direction[top_real].mean()),
        "top100_recall": float(len(set(top_real) & set(top_pred)) / 100.0),
        "n_direction_informative": int(informative.sum()),
    }


def plot_gene_quadrant(x: np.ndarray, y: np.ndarray, stem: Path,
                       panel_title: str | None = None, show_legend: bool = True):
    """One KO-specific direction-concordance scatter, GSE208240 style."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    informative = (x != 0) & (y != 0)
    direction = np.sign(x) == np.sign(y)
    same = direction & informative
    discordant = (~direction) & informative
    neutral = ~informative
    top100 = np.zeros(len(x), dtype=bool)
    top100[np.argsort(np.abs(x))[-100:]] = True

    fig, ax = plt.subplots(figsize=(3.5, 3.35))
    ax.scatter(x[neutral], y[neutral], s=4, c="#BDBDBD", alpha=0.20, linewidths=0,
               rasterized=False, label="Zero observed \u0394 (not scored)")
    ax.scatter(x[discordant], y[discordant], s=5, c=COLORS["discordant"], alpha=0.28,
               linewidths=0, rasterized=False, label="Discordant direction")
    ax.scatter(x[same], y[same], s=5, c=COLORS["consistent"], alpha=0.24,
               linewidths=0, rasterized=False, label="Concordant direction")
    ax.scatter(x[top100], y[top100], s=15, facecolors="none", edgecolors=COLORS["text"],
               linewidths=0.45, alpha=0.9, label="Top 100 observed changes")

    ax.axhline(0, color=COLORS["neutral"], lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.axvline(0, color=COLORS["neutral"], lw=0.7, ls=(0, (2, 2)), zorder=0)

    xlim = _nice_symmetric_limit(x)
    ylim = _nice_symmetric_limit(y)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("Observed \u0394 mean log-normalized expression")
    ax.set_ylabel("Predicted \u0394 mean log-normalized expression")

    m = compute_metrics(x, y)
    if panel_title:
        ax.set_title(panel_title, loc="left", weight="bold", pad=5)
    stats_text = (
        f"Pearson r = {m['pearson']:.3f}\n"
        f"{format_p_value(m['pearson_p'])}\n"
        f"Spearman \u03c1 = {m['spearman']:.3f}\n"
        f"{format_p_value(m['spearman_p'])}\n"
        f"Direction agreement = {100 * m['direction_agreement']:.1f}%\n"
        f"Top 100 agreement = {100 * m['top100_direction_agreement']:.0f}%\n"
        f"n = {m['n_genes']:,} genes"
    )
    # right-aligned, same block style as the correlation figure. Anchored to the
    # empty lower-right quadrant (observed>0, predicted<0 holds 0 of 32,284
    # genes here) so the dense diagonal, including the extreme tail, stays visible.
    ax.text(0.98, 0.04, stats_text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.6, color=COLORS["text"], linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#BDBDBD",
                  "lw": 0.55, "alpha": 0.94}, zorder=5)
    ax.tick_params(labelsize=6.5, length=2.5)
    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        order = [2, 1, 3, 0]
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  loc="upper left", bbox_to_anchor=(0.0, -0.19), ncol=1,
                  fontsize=6, handletextpad=0.4, borderaxespad=0)
        fig.subplots_adjust(left=0.20, right=0.92, top=0.90, bottom=0.30)
    else:
        fig.subplots_adjust(left=0.20, right=0.94, top=0.88, bottom=0.16)
    return fig, m


def plot_gene_correlation(x: np.ndarray, y: np.ndarray, stem: Path):
    """Standard observed-vs-predicted scatter, GSE208240 style."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    fit_r2 = float(pearson.statistic ** 2)

    x_pad = max(0.02, 0.05 * (x.max() - x.min()))
    y_pad = max(0.05, 0.04 * (y.max() - y.min()))
    xlim = (float(x.min() - x_pad), float(x.max() + x_pad))
    ylim = (float(y.min() - y_pad), float(y.max() + y_pad))
    grid = np.linspace(xlim[0], xlim[1], 300)

    fig, ax = plt.subplots(figsize=(3.5, 3.25))
    ax.scatter(x, y, s=5, c="#6BAED6", alpha=0.28, linewidths=0, rasterized=False)
    ax.plot(grid, slope * grid + intercept, color=COLORS["top100"], lw=1.25,
            label="Linear regression", zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Observed pseudobulk \u0394")
    ax.set_ylabel("Predicted pseudobulk \u0394")
    ax.set_title(f"{GENE} knockout | predicted versus observed", loc="left",
                 weight="bold", fontsize=8.0, pad=14)
    ax.text(0, 1.02, f"{DATASET} | {MODEL} | each point is one response gene",
            transform=ax.transAxes, fontsize=6.1, color=COLORS["neutral"], va="bottom")
    ax.text(0.97, 0.98,
            (f"Pearson r = {pearson.statistic:.3f}\n"
             f"{format_p_value(pearson.pvalue)}\n"
             f"Spearman \u03c1 = {spearman.statistic:.3f}\n"
             f"{format_p_value(spearman.pvalue)}\n"
             f"Linear-fit R\u00b2 = {fit_r2:.3f}\n"
             f"n = {len(x):,} genes"),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
            color=COLORS["text"], linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#BDBDBD",
                  "lw": 0.55, "alpha": 0.94}, zorder=5)
    ax.grid(True, color="#E2E2E2", lw=0.5, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, length=2.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.18), fontsize=6.2,
              handlelength=1.8, borderaxespad=0)
    fig.subplots_adjust(left=0.19, right=0.95, top=0.86, bottom=0.25)
    return fig, {
        "n_genes": int(len(x)),
        "pearson": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "linear_fit_r2": fit_r2,
    }


def _json_safe(obj):
    """Recursively turn non-finite floats into null so the JSON stays valid."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source data not found: {SOURCE}")
    df = pd.read_csv(SOURCE)

    x_all = df["observed_delta"].to_numpy(float)
    y_all = df["predicted_delta"].to_numpy(float)

    # ---- 1. direction quadrant (pooled) ----
    fig, m_quad = plot_gene_quadrant(
        x_all, y_all, FIG_DIR / f"Fig_{GENE}_direction_quadrant_{DATASET}_{MODEL}",
        panel_title=f"{GENE} knockdown | {DATASET}")
    files1 = export_figure(fig, FIG_DIR / f"Fig_{GENE}_direction_quadrant_{DATASET}_{MODEL}")

    # ---- 2. prediction vs observed correlation ----
    fig2, m_corr = plot_gene_correlation(
        x_all, y_all, FIG_DIR / f"Fig_{GENE}_prediction_experiment_correlation_{DATASET}_{MODEL}")
    files2 = export_figure(
        fig2, FIG_DIR / f"Fig_{GENE}_prediction_experiment_correlation_{DATASET}_{MODEL}")

    # ---- metrics + QA ----
    metrics = {
        "dataset": DATASET, "target_gene": GENE, "model": MODEL,
        "style_reference": "GSE208240_direction_consistency/scripts/figure_common.py",
        "pooled_quadrant": m_quad,
        "pooled_correlation": m_corr,
        "target_gene_excluded": True,
        "p_value_note": (
            "scipy returns p = 0.0 for both tests because the true P underflows "
            "IEEE double precision (n = 32,284 with r = 0.995 / rho = 0.818); the "
            "figures therefore report 'P < 1e-300'."),
        "interpretation_note": (
            "Direction agreement is near-unity because this HGNN-Diff checkpoint "
            "denoises/regularizes observed profiles under the perturbation label "
            "(probe_label_swap.py: swapping the label leaves output bit-identical). "
            "The figure documents that the predicted response reproduces the observed "
            "response direction; it is not evidence of an independent causal "
            "prediction of the knockout state."
        ),
    }
    (FIG_DIR / f"GSE229190_TLR2_HGNN_diff_gse208240_style_metrics.json").write_text(
        json.dumps(_json_safe(metrics), ensure_ascii=False, indent=2), encoding="utf-8")

    # unified stats table for both figures (same columns, P values included)
    def _row(name: str, m: dict) -> dict:
        return {
            "figure": name,
            "n_genes": m["n_genes"],
            "pearson_r": round(m["pearson"], 6),
            "pearson_P": format_p_value(m["pearson_p"]),
            "spearman_rho": round(m["spearman"], 6),
            "spearman_P": format_p_value(m["spearman_p"]),
            "direction_agreement_pct": (
                round(100 * m["direction_agreement"], 2) if "direction_agreement" in m else ""),
            "top100_direction_agreement_pct": (
                round(100 * m["top100_direction_agreement"], 1)
                if "top100_direction_agreement" in m else ""),
            "top100_recall": m.get("top100_recall", ""),
            "linear_fit_r2": (round(m["linear_fit_r2"], 6) if "linear_fit_r2" in m else ""),
        }

    stats_csv = FIG_DIR / f"{DATASET}_{GENE}_{MODEL}_gse208240_style_stats.csv"
    pd.DataFrame([_row("direction_quadrant", m_quad),
                  _row("prediction_experiment_correlation", m_corr)]).to_csv(
        stats_csv, index=False, float_format="%.6g", encoding="utf-8-sig")

    lines = [
        "# QA notes",
        "",
        f"- {GENE} direction-consistency figures in the GSE208240 package style.",
        "- Backend: Python/matplotlib only; style block (rcParams, COLORS, "
        "_nice_symmetric_limit, export set) copied from GSE208240 figure_common.py.",
        f"- Directly perturbed target gene ({GENE}) excluded; n = 32284 response genes.",
        "- informativeness requires non-zero \u0394 in BOTH modalities; concordance = "
        "sign(observed \u0394) == sign(predicted \u0394).",
        "- Top 100 = largest |observed \u0394|, selected before checking direction; "
        "top100_recall = overlap with top-100 |predicted \u0394| / 100.",
        "- Stats boxes share one layout and sit right-aligned in both figures: "
        "Pearson r + P, Spearman rho + P, figure-specific lines, then n. "
        "P values come from scipy.stats.pearsonr / spearmanr and are rendered by a "
        "single helper (format_p_value); both tests underflow to P < 1e-300 here.",
        "- Vertical anchor differs by panel: the correlation figure keeps the box in "
        "the upper-right (as in the reference), the quadrant figure anchors it to the "
        "empty lower-right quadrant (observed > 0 / predicted < 0 holds 0 of 32,284 "
        "genes), so the dense diagonal stays fully visible.",
        "- GSE229190_TLR2_HGNN_diff_gse208240_style_stats.csv repeats both boxes as "
        "one table with identical columns (r, P, rho, P, agreement, n).",
        "- Export: editable SVG + vector PDF + 600-dpi PNG (no TIFF, no tight bbox, "
        "fixed subplots_adjust as in the reference).",
        f"- Pooled Pearson r = {m_quad['pearson']:.6f}; direction agreement = "
        f"{100 * m_quad['direction_agreement']:.3f}%; top-100 agreement = "
        f"{100 * m_quad['top100_direction_agreement']:.1f}%.",
        "",
        "## Exported files",
        "",
    ]
    lines.extend(f"- {p.name}" for p in (files1 + files2 + [stats_csv]))
    (FIG_DIR / f"GSE229190_TLR2_HGNN_diff_gse208240_style_QA_NOTES.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print("QUADRANT pooled:", json.dumps(m_quad, ensure_ascii=False))
    print("CORRELATION pooled:", json.dumps(m_corr, ensure_ascii=False))
    print("FILES:", [p.name for p in (files1 + files2)])


if __name__ == "__main__":
    main()
