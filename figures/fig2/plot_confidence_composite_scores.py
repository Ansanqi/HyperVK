from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_XLSX = Path(__file__).resolve().parent / "data.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = "Figure_C_graph_models_composite_scores_CI"

DATASETS = ["AIVC", "Replogle", "perturbBase", "scperturbase"]
DATASET_LABELS = {
    "AIVC": "AIVC",
    "Replogle": "Replogle",
    "perturbBase": "PerturbBase",
    "scperturbase": "scPerturbBase",
}
ALL_MODEL_ORDER = [
    "TF",
    "state",
    "GAT+TF",
    "GCN+TF",
    "HGAT+TF",
    "HGNN+TF",
    "squidiff",
    "perturbdiff",
    "GAT+diff",
    "GCN+diff",
    "HGAT+diff",
    "HGNN+diff",
]
DISPLAY_MODEL_ORDER = [
    "GAT+TF",
    "GCN+TF",
    "HGAT+TF",
    "HGNN+TF",
    "GAT+diff",
    "GCN+diff",
    "HGAT+diff",
    "HGNN+diff",
]
MODEL_LABELS = {
    "TF": "Transformer",
    "state": "State",
    "GAT+TF": "GAT+Transformer",
    "GCN+TF": "GCN+Transformer",
    "HGAT+TF": "HyperGAT+Transformer",
    "HGNN+TF": "HyperGNN+Transformer",
    "squidiff": "SquiDiff",
    "perturbdiff": "PerturbDiff",
    "GAT+diff": "GAT+Diffusion",
    "GCN+diff": "GCN+Diffusion",
    "HGAT+diff": "HyperGAT+Diffusion",
    "HGNN+diff": "HyperGNN+Diffusion",
}
MODEL_COLORS = {
    "TF": "#B5B8B7",
    "state": "#A8CADF",
    "GAT+TF": "#F3E9D0",
    "GCN+TF": "#DBE9F2",
    "HGAT+TF": "#D2ECEC",
    "HGNN+TF": "#E3D8E9",
    "squidiff": "#E8CDD0",
    "perturbdiff": "#A6CEA8",
    "GAT+diff": "#E8CA83",
    "GCN+diff": "#A8CADF",
    "HGAT+diff": "#9BCED0",
    "HGNN+diff": "#B7A1C8",
}
METRICS = ["R2", "P", "MSE", "MAE", "AUPRC", "DirAgr"]
HIGHER_IS_BETTER = {"R2", "P", "AUPRC", "DirAgr"}


def read_workbook() -> pd.DataFrame:
    """Convert the block-formatted first worksheet to tidy long-form data."""
    raw = pd.read_excel(INPUT_XLSX, sheet_name=0, header=None)

    column_map: list[tuple[str, str, int]] = []
    active_dataset: str | None = None
    for col in range(2, raw.shape[1]):
        if pd.notna(raw.iat[0, col]):
            active_dataset = str(raw.iat[0, col]).strip()
        run_value = raw.iat[1, col]
        if active_dataset in DATASETS and pd.notna(run_value):
            run = str(run_value).strip()
            if run.lower().startswith("run"):
                column_map.append((active_dataset, run, col))

    body = raw.iloc[3:].copy()
    body.iloc[:, 0] = body.iloc[:, 0].ffill()
    records: list[dict[str, object]] = []
    for _, row in body.iterrows():
        model = str(row.iloc[0]).strip()
        metric = str(row.iloc[1]).strip()
        if model not in ALL_MODEL_ORDER or metric not in METRICS:
            continue
        for dataset, run, col in column_map:
            cell_value = row.iloc[col]
            if isinstance(cell_value, str):
                # Accept Excel cells such as "1.6153," while preserving the number.
                cell_value = cell_value.replace(",", "").strip()
            value = pd.to_numeric(cell_value, errors="coerce")
            if pd.notna(value):
                records.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "run": run,
                        "metric": metric,
                        "raw_value": float(value),
                    }
                )

    long_df = pd.DataFrame.from_records(records)
    if long_df.empty:
        raise RuntimeError("No usable model scores were found in the workbook.")
    return long_df


def calculate_composite_scores(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Direction-normalize six metrics using dataset-wide observed ranges."""
    score_df = long_df.copy()
    ranges = (
        score_df.groupby(["dataset", "metric"], observed=True)["raw_value"]
        .agg(metric_min="min", metric_max="max")
        .reset_index()
    )
    score_df = score_df.merge(ranges, on=["dataset", "metric"], how="left")
    span = score_df["metric_max"] - score_df["metric_min"]
    higher = score_df["metric"].isin(HIGHER_IS_BETTER)
    score_df["normalized_score"] = np.where(
        span.eq(0),
        0.5,
        np.where(
            higher,
            (score_df["raw_value"] - score_df["metric_min"]) / span,
            (score_df["metric_max"] - score_df["raw_value"]) / span,
        ),
    )

    metric_counts = (
        score_df.groupby(["dataset", "model", "run"], observed=True)["metric"]
        .nunique()
        .rename("metric_count")
        .reset_index()
    )
    incomplete = metric_counts.loc[metric_counts["metric_count"] != len(METRICS)]
    if not incomplete.empty:
        raise RuntimeError(f"Incomplete six-metric run(s):\n{incomplete.to_string(index=False)}")

    run_scores = (
        score_df.groupby(["dataset", "model", "run"], observed=True)["normalized_score"]
        .mean()
        .rename("composite_score")
        .reset_index()
    )
    run_scores["dataset"] = pd.Categorical(run_scores["dataset"], DATASETS, ordered=True)
    run_scores["model"] = pd.Categorical(run_scores["model"], ALL_MODEL_ORDER, ordered=True)
    run_scores = run_scores.sort_values(["dataset", "model", "run"]).reset_index(drop=True)
    return score_df, run_scores


def summarize_runs(run_scores: pd.DataFrame) -> pd.DataFrame:
    summary = (
        run_scores.groupby(["dataset", "model"], observed=True)["composite_score"]
        .agg(n="count", mean="mean", sd="std")
        .reset_index()
    )
    t_critical = {2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
    summary["t_critical"] = summary["n"].map(lambda n: t_critical.get(int(n) - 1, 1.959963985))
    summary["ci_half_width"] = summary["t_critical"] * summary["sd"] / np.sqrt(summary["n"])
    summary["ci_lower"] = summary["mean"] - summary["ci_half_width"]
    summary["ci_upper"] = summary["mean"] + summary["ci_half_width"]
    return summary


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.edgecolor": "#9FB7D5",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_figure(run_scores: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    configure_style()
    rng = np.random.default_rng(20261022)
    y = np.arange(len(DISPLAY_MODEL_ORDER))
    fig, axes = plt.subplots(
        1,
        len(DATASETS),
        figsize=(7.2, 5.55),
        sharey=True,
        gridspec_kw={"wspace": 0.16},
    )

    for dataset_index, (ax, dataset) in enumerate(zip(axes, DATASETS, strict=True)):
        panel_summary = summary.loc[summary["dataset"] == dataset].set_index("model")
        panel_runs = run_scores.loc[run_scores["dataset"] == dataset]

        # Separate the prediction heads and emphasize the proposed HGdiff model.
        ax.axhspan(6.58, 7.42, color="#F1ECF4", zorder=0)
        ax.axhline(3.5, color="#C7D9E7", lw=0.8, ls=(0, (3, 3)), zorder=1)

        for yi, model in enumerate(DISPLAY_MODEL_ORDER):
            row = panel_summary.loc[model]
            mean = float(row["mean"])
            ci_low = max(0.0, float(row["ci_lower"]))
            ci_high = min(1.0, float(row["ci_upper"]))
            ax.barh(
                yi,
                mean,
                height=0.58,
                color=MODEL_COLORS[model],
                alpha=0.78,
                edgecolor="#71689F" if model == "HGNN+diff" else "none",
                linewidth=1.0 if model == "HGNN+diff" else 0,
                zorder=2,
            )
            ax.errorbar(
                mean,
                yi,
                xerr=np.array([[mean - ci_low], [ci_high - mean]]),
                fmt="none",
                ecolor="#3E4040",
                elinewidth=0.9,
                capsize=2.1,
                capthick=0.9,
                zorder=4,
            )
            points = panel_runs.loc[panel_runs["model"] == model, "composite_score"].to_numpy()
            jitter = rng.uniform(-0.14, 0.14, size=len(points))
            ax.scatter(
                points,
                yi + jitter,
                s=11,
                facecolor="#6A6A69",
                edgecolor="white",
                linewidth=0.35,
                alpha=0.83,
                zorder=5,
            )

        ax.set_title(DATASET_LABELS[dataset], pad=9, color="#282828")
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1.0"])
        ax.xaxis.grid(True, color="#D8E6EF", linewidth=0.75, zorder=0)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9FB7D5")
        if dataset_index == 0:
            labels = [MODEL_LABELS[m] for m in DISPLAY_MODEL_ORDER]
            ax.set_yticks(y, labels)
            tick_labels = ax.get_yticklabels()
            tick_labels[-1].set_color(MODEL_COLORS["HGNN+diff"])
            tick_labels[-1].set_fontweight("bold")
            ax.text(
                -1.78,
                1.5,
                "Transformer head",
                rotation=90,
                ha="center",
                va="center",
                transform=ax.get_yaxis_transform(),
                color="#586C7B",
                fontsize=8,
                fontweight="bold",
            )
            ax.text(
                -1.78,
                5.5,
                "Diffusion head",
                rotation=90,
                ha="center",
                va="center",
                transform=ax.get_yaxis_transform(),
                color="#586C7B",
                fontsize=8,
                fontweight="bold",
            )
        else:
            ax.tick_params(labelleft=False)

    # The y axis is shared, so invert it once (not once per panel).
    axes[0].invert_yaxis()

    fig.suptitle(
        "Graph neural network model performance across four benchmark datasets",
        x=0.505,
        y=0.988,
        fontsize=13.5,
        fontweight="bold",
        color="#282828",
    )
    fig.text(0.012, 0.985, "c", ha="left", va="top", fontsize=14, fontweight="bold", color="#282828")
    fig.text(
        0.53,
        0.035,
        "Value-normalized composite score",
        ha="center",
        va="center",
        fontsize=9,
        color="#6A6A69",
    )
    fig.text(
        0.53,
        0.012,
        "Bars show means; error bars show 95% confidence intervals; points show five runs. Normalization uses the complete model set.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#71689F",
    )
    fig.subplots_adjust(left=0.285, right=0.985, top=0.82, bottom=0.15)
    return fig


def main() -> None:
    long_df = read_workbook()
    normalized_metrics, run_scores = calculate_composite_scores(long_df)
    summary = summarize_runs(run_scores)
    display_runs = run_scores.loc[run_scores["model"].isin(DISPLAY_MODEL_ORDER)].copy()
    display_summary = summary.loc[summary["model"].isin(DISPLAY_MODEL_ORDER)].copy()

    observed_counts = run_scores.groupby(["dataset", "model"], observed=True).size()
    expected_counts = {model: (4 if model == "state" else 5) for model in ALL_MODEL_ORDER}
    unexpected = [
        (str(dataset), str(model), int(count), expected_counts[str(model)])
        for (dataset, model), count in observed_counts.items()
        if int(count) != expected_counts[str(model)]
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected run counts: {unexpected}")

    normalized_metrics.to_csv(OUTPUT_DIR / f"{OUTPUT_STEM}_metric_source_data.csv", index=False)
    display_runs.assign(
        dataset=display_runs["dataset"].astype(str),
        model=display_runs["model"].astype(str),
    ).to_csv(OUTPUT_DIR / f"{OUTPUT_STEM}_run_scores.csv", index=False)
    display_summary.assign(
        dataset=display_summary["dataset"].astype(str),
        model=display_summary["model"].astype(str),
    ).to_csv(OUTPUT_DIR / f"{OUTPUT_STEM}_summary.csv", index=False)

    fig = plot_figure(display_runs, display_summary)
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", format="png", dpi=300, bbox_inches="tight")
    fig.savefig(
        OUTPUT_DIR / f"{OUTPUT_STEM}.tiff",
        format="tiff",
        dpi=300,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    print(f"Saved figure files to: {OUTPUT_DIR}")
    print("Run counts by dataset and model:")
    print(observed_counts.to_string())


if __name__ == "__main__":
    main()
