from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(__file__).resolve().parent / "data.xlsx"
OUTPUT_STEM = Path(__file__).resolve().parent / "Figure_A_mean_runs_four_datasets_radar"

METRICS = ["R2", "P", "MSE", "MAE", "AUPRC", "DirAgr"]
METRIC_LABELS = [r"$R^2$", "P", "MSE", "MAE", "AUPRC", "DirAgr"]
LOWER_IS_BETTER = {"MSE", "MAE"}

# Only the five models requested for this mean-of-runs radar figure.
MODEL_ORDER = ["TF", "squidiff", "perturbdiff", "state", "HGNN+diff"]
HIGHLIGHT_MODEL = "HGNN+diff"

MODEL_LABELS = {
    "TF": "Transformer",
    "squidiff": "SquiDiff",
    "perturbdiff": "PerturbDiff",
    "state": "State",
    "HGNN+diff": "HyperGNN+Diffusion",
}

MODEL_COLORS = {
    "TF": "#B5B8B7",
    "squidiff": "#E8CDD0",
    "perturbdiff": "#A6CEA8",
    "state": "#A8CADF",
    "HGNN+diff": "#B7A1C8",
}

MODEL_MARKERS = {
    "TF": "P",
    "squidiff": "X",
    "perturbdiff": "v",
    "state": "*",
    "HGNN+diff": "D",
}

DATASET_LABELS = {
    "aivc": "AIVC",
    "replogle": "Replogle",
    "perturbbase": "PerturbBase",
    "scperturbase": "scPerturbBase",
}


def clean_numeric(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = re.sub(r"[\uFF0C,\s]+", "", str(value).strip())
    try:
        return float(text)
    except ValueError:
        return np.nan


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "legend.frameon": False,
        }
    )


def load_mean_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Average raw metrics across runs, then rank the five model means."""
    raw = pd.read_excel(path, sheet_name=0, header=None)

    run_columns: list[tuple[str, str, int]] = []
    current_dataset: str | None = None
    for col_idx in range(2, raw.shape[1]):
        dataset_cell = raw.iat[0, col_idx]
        if pd.notna(dataset_cell) and str(dataset_cell).strip():
            current_dataset = str(dataset_cell).strip()
        run_cell = raw.iat[1, col_idx]
        if (
            current_dataset is not None
            and current_dataset.lower() != "geo"
            and pd.notna(run_cell)
            and re.fullmatch(r"run\s*\d+", str(run_cell).strip(), flags=re.IGNORECASE)
        ):
            run_columns.append((current_dataset, str(run_cell).strip(), col_idx))

    dataset_names = list(dict.fromkeys(dataset for dataset, _, _ in run_columns))
    if len(dataset_names) != 4:
        raise ValueError(
            f"Expected four non-GEO datasets, found {len(dataset_names)}: {dataset_names}"
        )

    data = raw.iloc[3:, :].copy()
    data[0] = data[0].ffill()
    data = data[data[1].isin(METRICS)].copy()

    rows: list[dict[str, object]] = []
    for _, row in data.iterrows():
        model = str(row[0]).strip()
        metric = str(row[1]).strip()
        if model not in MODEL_ORDER:
            continue
        for dataset_name, run_name, col_idx in run_columns:
            value = clean_numeric(row[col_idx])
            if not np.isnan(value):
                rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model,
                        "metric": metric,
                        "run": run_name,
                        "raw_value": value,
                    }
                )

    run_values = pd.DataFrame(rows)
    if run_values.empty:
        raise ValueError("No values were parsed from the workbook.")

    counts = (
        run_values.groupby(["dataset", "model", "metric"])["run"]
        .nunique()
        .rename("n_runs")
        .reset_index()
    )
    counts["expected_runs"] = np.where(counts["model"].eq("state"), 4, 5)
    invalid = counts[counts["n_runs"] != counts["expected_runs"]]
    if not invalid.empty:
        raise ValueError(
            "Unexpected run counts (State should have 4; other selected models should have 5):\n"
            + invalid.to_string(index=False)
        )

    summary = (
        run_values.groupby(["dataset", "model", "metric"], sort=False)
        .agg(n_runs=("run", "nunique"), mean_raw_value=("raw_value", "mean"))
        .reset_index()
    )

    # Rank only the five displayed model means. Higher is better except for errors.
    summary["rank"] = np.nan
    summary["relative_score"] = np.nan
    for (_, metric), index in summary.groupby(["dataset", "metric"]).groups.items():
        values = summary.loc[index, "mean_raw_value"]
        ascending = metric in LOWER_IS_BETTER
        ranks = values.rank(method="average", ascending=ascending)
        n_models = len(values)
        if n_models != len(MODEL_ORDER):
            raise ValueError(
                f"Expected {len(MODEL_ORDER)} models for each dataset/metric, found {n_models}."
            )
        summary.loc[index, "rank"] = ranks
        summary.loc[index, "relative_score"] = 1.0 - (ranks - 1.0) / (n_models - 1.0)

    return run_values, summary, dataset_names


def draw_dataset_radar(ax: mpl.axes.Axes, data: pd.DataFrame, dataset_name: str) -> None:
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(METRIC_LABELS, fontsize=5.4, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels([])
    ax.grid(color="#D8E6EF", linewidth=0.55)
    ax.spines["polar"].set_color("#9FB7D5")
    ax.spines["polar"].set_linewidth(0.8)

    plot_order = [model for model in MODEL_ORDER if model != HIGHLIGHT_MODEL] + [HIGHLIGHT_MODEL]
    for model in plot_order:
        values = (
            data[data["model"] == model]
            .set_index("metric")
            .reindex(METRICS)["relative_score"]
            .to_numpy(dtype=float)
        )
        closed_values = np.r_[values, values[0]]
        highlight = model == HIGHLIGHT_MODEL
        color = MODEL_COLORS[model]
        ax.plot(
            closed_angles,
            closed_values,
            color=color,
            lw=2.7 if highlight else 1.25,
            marker=MODEL_MARKERS[model],
            ms=4.3 if highlight else 3.0,
            markerfacecolor=color,
            markeredgecolor="white" if highlight else color,
            markeredgewidth=0.8 if highlight else 0.3,
            alpha=1.0 if highlight else 0.82,
            zorder=10 if highlight else 3,
            label=MODEL_LABELS[model],
        )
        if highlight:
            ax.fill(closed_angles, closed_values, color=color, alpha=0.11, zorder=2)

    ax.set_title(dataset_name, fontsize=7.3, fontweight="bold", pad=9, color="#282828")


def save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), facecolor="white", dpi=600, bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        facecolor="white",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def build_figure(input_path: Path, output_stem: Path) -> None:
    apply_style()
    run_values, summary, dataset_names = load_mean_data(input_path)

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(183 / 25.4, 80 / 25.4),
        subplot_kw={"projection": "polar"},
        facecolor="white",
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.75, bottom=0.34, wspace=0.52)

    for ax, dataset_name in zip(axes, dataset_names):
        subset = summary[summary["dataset"] == dataset_name]
        draw_dataset_radar(ax, subset, DATASET_LABELS.get(dataset_name.lower(), dataset_name))

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.155),
        ncol=5,
        fontsize=5.0,
        handlelength=2.0,
        columnspacing=0.9,
        labelspacing=0.45,
        frameon=False,
    )
    for legend_text in legend.get_texts():
        if legend_text.get_text() == MODEL_LABELS[HIGHLIGHT_MODEL]:
            legend_text.set_color(MODEL_COLORS[HIGHLIGHT_MODEL])
            legend_text.set_fontweight("bold")

    fig.suptitle(
        "Mean performance across four benchmark datasets",
        x=0.055,
        y=0.96,
        ha="left",
        fontsize=10.0,
        fontweight="bold",
        color="#282828",
    )
    fig.text(
        0.5,
        0.075,
        "Direction-aware ranks across the five displayed model means (best = 1; worst = 0); MSE and MAE are reverse-ranked.",
        ha="center",
        va="center",
        fontsize=4.8,
        color="#6A6A69",
    )
    fig.text(
        0.5,
        0.035,
        "Means use five runs, except State (four runs); State uses the test split and the remaining models use the validation split.",
        ha="center",
        va="center",
        fontsize=4.5,
        color="#71689F",
    )

    save_figure(fig, output_stem)
    run_values.to_csv(
        output_stem.with_name(output_stem.name + "_run_values.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        output_stem.with_name(output_stem.name + "_source_data.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw four radar panels using mean metrics across repeated runs for five models."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input Excel workbook")
    parser.add_argument("--output", type=Path, default=OUTPUT_STEM, help="Output path without extension")
    args = parser.parse_args()
    build_figure(args.input, args.output)
    print(f"Created mean-of-runs four-dataset radar figure: {args.output}")


if __name__ == "__main__":
    main()
