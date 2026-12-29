from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_CSV = Path(__file__).resolve().parent / "squidiffdata.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = "Figure_C_squidiff_embedding_gain_runs"

MODEL_ORDER = [
    "Squidiff",
    "PerturbDiff",
    "GAT-Diffusion",
    "GCN-Diffusion",
    "HyperGAT-Diffusion",
    "HGNN-Diffusion",
]
DISPLAY_MODELS = MODEL_ORDER[1:]
MODEL_LABELS = {
    "Squidiff": "SquiDiff",
    "PerturbDiff": "PerturbDiff",
    "GAT-Diffusion": "GAT+Diffusion",
    "GCN-Diffusion": "GCN+Diffusion",
    "HyperGAT-Diffusion": "HyperGAT+Diffusion",
    "HGNN-Diffusion": "HyperGNN+Diffusion",
}
METRIC_COLUMNS = {
    "R²": "val_R2",
    "P": "val_Pearson",
    "MSE": "val_MSE",
    "MAE": "val_MAE",
    "AUPRC": "val_AUPRC",
    "DirAgr": "val_Diragr",
}
METRIC_ORDER = list(METRIC_COLUMNS)
LOWER_IS_BETTER = {"MSE", "MAE"}
METRIC_COLORS = {
    "R²": "#ADC5DE",
    "P": "#5E8EB7",
    "MSE": "#E8C28C",
    "MAE": "#C99157",
    "AUPRC": "#59AAA5",
    "DirAgr": "#9670AC",
}
MODEL_COLORS = {
    "PerturbDiff": "#A6CEA8",
    "GAT-Diffusion": "#E8CA83",
    "GCN-Diffusion": "#A8CADF",
    "HyperGAT-Diffusion": "#9BCED0",
    "HGNN-Diffusion": "#B7A1C8",
}


def load_run_values() -> pd.DataFrame:
    source = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    missing_columns = {"model", *METRIC_COLUMNS.values()} - set(source.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    selected = source.loc[source["model"].isin(MODEL_ORDER)].copy()
    selected["run"] = selected.groupby("model", sort=False).cumcount() + 1
    run_counts = selected.groupby("model").size().reindex(MODEL_ORDER)
    if run_counts.isna().any() or not run_counts.eq(5).all():
        raise ValueError(f"Expected five runs for every diffusion model:\n{run_counts}")

    records: list[dict[str, object]] = []
    for _, row in selected.iterrows():
        for metric, column in METRIC_COLUMNS.items():
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.isna(value):
                raise ValueError(
                    f"Missing value for model={row['model']}, run={row['run']}, metric={metric}"
                )
            records.append(
                {
                    "model": row["model"],
                    "run": int(row["run"]),
                    "metric": metric,
                    "raw_validation_value": float(value),
                }
            )
    return pd.DataFrame.from_records(records)


def calculate_direction_aware_gain(run_values: pd.DataFrame) -> pd.DataFrame:
    """Normalize each metric, orient higher as better, then subtract the SquiDiff mean."""
    scored_parts: list[pd.DataFrame] = []
    for metric in METRIC_ORDER:
        part = run_values.loc[run_values["metric"] == metric].copy()
        minimum = part["raw_validation_value"].min()
        maximum = part["raw_validation_value"].max()
        span = maximum - minimum
        if span == 0:
            part["direction_normalized_score"] = 0.5
        elif metric in LOWER_IS_BETTER:
            part["direction_normalized_score"] = (
                maximum - part["raw_validation_value"]
            ) / span
        else:
            part["direction_normalized_score"] = (
                part["raw_validation_value"] - minimum
            ) / span
        part["normalization_min"] = minimum
        part["normalization_max"] = maximum
        scored_parts.append(part)

    scored = pd.concat(scored_parts, ignore_index=True)
    baseline = (
        scored.loc[scored["model"] == "Squidiff"]
        .groupby("metric", observed=True)["direction_normalized_score"]
        .mean()
        .rename("squidiff_normalized_score")
        .reset_index()
    )
    scored = scored.merge(baseline, on="metric", how="left", validate="many_to_one")
    scored["gain_vs_squidiff_pp"] = 100.0 * (
        scored["direction_normalized_score"] - scored["squidiff_normalized_score"]
    )
    scored["model"] = pd.Categorical(scored["model"], MODEL_ORDER, ordered=True)
    scored["metric"] = pd.Categorical(scored["metric"], METRIC_ORDER, ordered=True)
    return scored.sort_values(["model", "metric", "run"]).reset_index(drop=True)


def summarize_gain(scored: pd.DataFrame) -> pd.DataFrame:
    summary = (
        scored.groupby(["model", "metric"], observed=True)["gain_vs_squidiff_pp"]
        .agg(n="count", mean_gain_pp="mean", sd="std")
        .reset_index()
    )
    # Five runs -> df=4 for the two-sided 95% t interval.
    summary["ci_half_width"] = 2.776445105 * summary["sd"] / np.sqrt(summary["n"])
    summary["ci_lower"] = summary["mean_gain_pp"] - summary["ci_half_width"]
    summary["ci_upper"] = summary["mean_gain_pp"] + summary["ci_half_width"]
    return summary


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.edgecolor": "#9FB7D5",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_gain(scored: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    configure_style()
    rng = np.random.default_rng(20261022)
    fig, axes = plt.subplots(
        1,
        len(METRIC_ORDER),
        figsize=(7.2, 3.15),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.17},
    )
    y = np.arange(len(DISPLAY_MODELS), dtype=float)
    displayed = scored.loc[scored["model"].isin(DISPLAY_MODELS)]
    x_min = min(-15.0, float(displayed["gain_vs_squidiff_pp"].min()) - 4.0)
    x_max = max(105.0, float(displayed["gain_vs_squidiff_pp"].max()) + 4.0)

    for metric_index, (ax, metric) in enumerate(zip(axes, METRIC_ORDER, strict=True)):
        metric_summary = summary.loc[summary["metric"] == metric].set_index("model")
        ax.axhspan(len(DISPLAY_MODELS) - 1.42, len(DISPLAY_MODELS) - 0.58, color="#F1ECF4", zorder=0)
        ax.axvline(0, color="#9DA09F", linewidth=0.8, zorder=1)

        for model_index, model in enumerate(DISPLAY_MODELS):
            row = metric_summary.loc[model]
            mean = float(row["mean_gain_pp"])
            ci = float(row["ci_half_width"])
            ax.barh(
                model_index,
                mean,
                height=0.58,
                color=MODEL_COLORS[model],
                edgecolor="#71689F" if model == "HGNN-Diffusion" else "white",
                linewidth=1.0 if model == "HGNN-Diffusion" else 0.35,
                alpha=0.88,
                zorder=2,
            )
            ax.errorbar(
                mean,
                model_index,
                xerr=ci,
                fmt="none",
                ecolor="#3E4040",
                elinewidth=0.75,
                capsize=1.8,
                capthick=0.75,
                zorder=4,
            )
            points = scored.loc[
                (scored["model"] == model) & (scored["metric"] == metric),
                "gain_vs_squidiff_pp",
            ].to_numpy()
            point_y = model_index + rng.uniform(-0.14, 0.14, size=len(points))
            ax.scatter(
                points,
                point_y,
                s=9,
                facecolor="#6A6A69",
                edgecolor="white",
                linewidth=0.3,
                alpha=0.82,
                zorder=5,
            )

        ax.set_title(metric, pad=8, color="#282828", fontweight="bold", fontsize=9)
        ax.set_xlim(x_min, x_max)
        ax.set_xticks([0, 50, 100])
        ax.xaxis.grid(True, color="#D8E6EF", linewidth=0.65, zorder=0)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9FB7D5")
        if metric_index == 0:
            ax.set_yticks(y, [MODEL_LABELS[m] for m in DISPLAY_MODELS])
            labels = ax.get_yticklabels()
            labels[-1].set_color("#8B73A7")
            labels[-1].set_fontweight("bold")
        else:
            ax.tick_params(labelleft=False)

    axes[0].invert_yaxis()
    fig.suptitle(
        "Metric-wise gains over SquiDiff on multi-gene perturbation validation",
        x=0.505,
        y=0.975,
        fontsize=11.2,
        fontweight="bold",
        color="#282828",
    )
    fig.text(
        0.55,
        0.045,
        "Gain over SquiDiff (percentage points)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#6A6A69",
    )
    fig.text(
        0.55,
        0.015,
        "Single-gene perturbation training; bars show means, error bars show 95% CIs, and points show five runs.",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#71689F",
    )
    fig.subplots_adjust(left=0.205, right=0.985, top=0.76, bottom=0.21)
    return fig


def main() -> None:
    run_values = load_run_values()
    scored = calculate_direction_aware_gain(run_values)
    summary = summarize_gain(scored)

    scored.assign(
        model=scored["model"].astype(str),
        metric=scored["metric"].astype(str),
    ).to_csv(OUTPUT_DIR / f"{OUTPUT_STEM}_source_data.csv", index=False, encoding="utf-8-sig")
    summary.assign(
        model=summary["model"].astype(str),
        metric=summary["metric"].astype(str),
    ).to_csv(OUTPUT_DIR / f"{OUTPUT_STEM}_summary.csv", index=False, encoding="utf-8-sig")

    fig = plot_gain(scored, summary)
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.svg", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        OUTPUT_DIR / f"{OUTPUT_STEM}.tiff",
        dpi=300,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    print("Saved:", OUTPUT_DIR / OUTPUT_STEM)
    print("Rows in run-level source data:", len(scored))
    print("Run counts:")
    count_text = scored.groupby(["model", "metric"], observed=True).size().unstack().to_string()
    print(count_text.replace("R²", "R2"))


if __name__ == "__main__":
    main()
