from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score


PACKAGE_DIR = Path(__file__).resolve().parents[1]
FIGURE_DIR = PACKAGE_DIR / "figures"
SOURCE_DIR = PACKAGE_DIR / "source_data"
QA_DIR = PACKAGE_DIR / "qa"

DATABASE_SOURCE = SOURCE_DIR / "GSE247599_NFKBIA_GCN_diff_direction_source.csv.gz"
LOCAL_SOURCE = SOURCE_DIR / "GSE247599_NFKBIA_GCN_diff_direction_source.csv.gz"
SUMMARY_SOURCE = SOURCE_DIR / "GSE247599_NFKBIA_GCN_diff_metrics.json"

DATASET = "GSE247599"
TARGET = "NFKBIA"
MODEL = "GCN_diff"

COLORS = {
    "all": "#9ECAE1",
    "top100": "#0F4D92",
    "agree": "#2C7FB8",
    "disagree": "#D95F59",
    "uninformative": "#BDBDBD",
    "fit": "#08306B",
    "text": "#252525",
    "grid": "#E6E6E6",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def prepare_source_data() -> pd.DataFrame:
    """Create a self-contained, filtered source table for the figures."""
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATABASE_SOURCE.exists():
        raise FileNotFoundError(f"Validation source not found: {DATABASE_SOURCE}")

    raw = pd.read_csv(DATABASE_SOURCE)
    required = {
        "dataset",
        "target_gene",
        "model",
        "response_gene",
        "real_delta",
        "predicted_delta",
        "input_observed",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = raw.loc[
        raw["input_observed"].astype(bool)
        & raw["real_delta"].notna()
        & raw["predicted_delta"].notna()
        & (raw["response_gene"].astype(str).str.upper() != TARGET)
    ].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["real_delta", "predicted_delta"]
    )
    df["abs_observed_delta"] = df["real_delta"].abs()
    df["abs_predicted_delta"] = df["predicted_delta"].abs()
    df["direction_informative"] = (
        (df["real_delta"] != 0) & (df["predicted_delta"] != 0)
    )
    df["direction_consistent"] = (
        np.sign(df["real_delta"].to_numpy(float))
        == np.sign(df["predicted_delta"].to_numpy(float))
    )
    df["observed_top100"] = False
    top_idx = df.nlargest(min(100, len(df)), "abs_observed_delta").index
    df.loc[top_idx, "observed_top100"] = True
    df = df.sort_values("response_gene").reset_index(drop=True)
    df.to_csv(LOCAL_SOURCE, index=False, compression="gzip")

    metrics = recompute_metrics(df)
    SUMMARY_SOURCE.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df


def load_source_data() -> pd.DataFrame:
    if not LOCAL_SOURCE.exists():
        return prepare_source_data()
    return pd.read_csv(LOCAL_SOURCE)


def recompute_metrics(df: pd.DataFrame) -> dict[str, float | int | str]:
    x = df["real_delta"].to_numpy(float)
    y = df["predicted_delta"].to_numpy(float)
    informative = (x != 0) & (y != 0)
    concordant = np.sign(x) == np.sign(y)
    top100 = df["observed_top100"].astype(bool).to_numpy()
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    return {
        "dataset": DATASET,
        "target_gene": TARGET,
        "model": MODEL,
        "n_genes": int(len(df)),
        "n_direction_informative": int(informative.sum()),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "linear_fit_r2": float(pearson.statistic**2),
        "prediction_r2": float(r2_score(x, y)),
        "all_direction_agreement": float(concordant[informative].mean()),
        "top100_direction_agreement": float(concordant[top100].mean()),
        "top100_n": int(top100.sum()),
        "selection_rule": "100 response genes with the largest absolute observed pseudobulk delta",
        "target_gene_excluded": True,
        "model_unobserved_genes_excluded": True,
    }


def load_metrics(df: pd.DataFrame) -> dict[str, float | int | str]:
    metrics = recompute_metrics(df)
    SUMMARY_SOURCE.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def p_text(p: float) -> str:
    if p < 1e-99:
        return "< 1e-99"
    if p < 0.001:
        return f"= {p:.1e}"
    return f"= {p:.3f}"


def add_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.14, 0.965, title, ha="left", va="top", fontsize=11, weight="bold")
    fig.text(0.14, 0.915, subtitle, ha="left", va="top", fontsize=7.2, color="#707070")


def data_limits(values: np.ndarray, pad_fraction: float = 0.05) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span == 0:
        span = max(abs(lo), 1.0)
    return lo - pad_fraction * span, hi + pad_fraction * span


def export_figure(fig: plt.Figure, stem: Path, dpi: int = 600) -> list[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, kwargs in (
        (".svg", {}),
        (".pdf", {}),
        (".png", {"dpi": dpi}),
        (".tiff", {"dpi": dpi}),
    ):
        out = stem.with_suffix(suffix)
        fig.savefig(out, bbox_inches="tight", **kwargs)
        outputs.append(out)
    plt.close(fig)
    return outputs


def write_qa(metrics: dict[str, float | int | str], files: list[Path]) -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# QA notes",
        "",
        "- Core conclusion: predicted NFKBIA-KO response is compared with the observed GSE247599 pseudobulk response.",
        "- Backend: Python/matplotlib only.",
        "- Directly perturbed target gene NFKBIA was excluded.",
        "- Genes absent from the model input were excluded.",
        "- Top 100 was selected by absolute observed delta, before checking predicted direction.",
        f"- Valid response genes: {metrics['n_genes']:,}.",
        f"- Direction-informative response genes: {metrics['n_direction_informative']:,}.",
        f"- Pearson r: {metrics['pearson_r']:.6f}.",
        f"- Linear-fit R2 (Pearson r squared): {metrics['linear_fit_r2']:.6f}.",
        f"- Direct prediction R2 retained for audit: {metrics['prediction_r2']:.6f}.",
        f"- All-gene direction agreement: {100 * float(metrics['all_direction_agreement']):.3f}%.",
        f"- Top-100 observed-response direction agreement: {100 * float(metrics['top100_direction_agreement']):.1f}%.",
        "- SVG/PDF use editable text; PNG/TIFF are exported at 600 dpi.",
        "",
        "## Exported files",
        "",
    ]
    lines.extend(f"- {path.name}" for path in files)
    (QA_DIR / "QA_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

