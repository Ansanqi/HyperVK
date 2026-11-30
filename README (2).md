# Graph-Enhanced Diffusion for Single-Cell Perturbation Modelling

This repository contains the eight graph-encoder × prediction-head configurations used in the HGNN-Diffusion comparison. HGNN-Diffusion is the main model; the other seven configurations provide architecture comparisons.

## Models

| Graph encoder | Transformer head | Diffusion head |
| --- | --- | --- |
| GAT | `GAT-TF/33.py` | `GAT-diff/gat_diffusion_new.py` |
| GCN | `GCN-TF/train_gcn_transformer.py` | `GCN-diff/GCN_diff_new.py` |
| HyperGAT | `HGAT-TF/HGAT_TF.py` | `HGAT-diff/HyperGAT_diff_new.py` |
| HGNN | `HGNN-TF/hgnn.py` | `HGNN-diff/HGNN_diff_new.py` |

`streaming_utils.py` implements shared streaming data loading. The GCN-, HyperGAT- and HGNN-diffusion scripts import the diffusion utilities from `GAT-diff/gat_diffusion_new.py`; keep that file in the package even when running only HGNN-Diffusion. `run.py` selects a model and supplies data/result paths without changing the scientific code.

## Environment

The included `environment.yml` is a compact environment derived from the project's original Conda export (Python 3.11 and the model-relevant packages). The full export contains platform-specific build strings and an absolute prefix, so this release uses a portable dependency list.

```bash
conda env create -f environment.yml
conda activate aicell-models
```

For GPU training, install a PyTorch build compatible with your CUDA driver according to the [official PyTorch instructions](https://pytorch.org/get-started/locally/) if the default package does not match your machine. Training was developed for a Linux GPU environment. The runner and path configuration also accept Windows paths; full training on Windows has not been exercised in this package.

## Input data

Place **processed** single-cell H5 inputs under `data/GEO/`, or point `--data-root` at an existing directory that contains `GEO/`. Raw GEO archives are not interchangeable with these prepared inputs. The eight scripts contain the same 13-file input list. Files, checkpoints, and result tables are excluded from Git by `.gitignore`.

```text
data/
└── GEO/
    ├── GSE132080.h5
    ├── GSE190604.h5
    └── ... (13 files; see data_manifest.tsv)
```

Check the input paths before training:

```bash
python run.py HGNN-diff --data-root /path/to/cell_data --check-data
```

`/path/to/cell_data` is the directory whose child is `GEO`; on Windows, pass the equivalent local path. Run the main model with:

```bash
python run.py HGNN-diff --data-root /path/to/cell_data --results-root ./results
```

Replace `HGNN-diff` with any model name in the table to run the other configurations. `run.py` forwards additional arguments to the underlying script. Results, plots, metrics and model checkpoints are written under `results/<model-name>/`.

The included scripts use their recorded settings: 10 training epochs, AdamW, a 13-file candidate list, and up to 500 sampled cells in evaluation for HGNN-Diffusion. Missing data files are skipped by the original training entry point; `--check-data` reports them explicitly. The diffusion evaluation builds graph conditions from measured expression and starts from a noisy version of that expression, so the included evaluation is a conditional reconstruction protocol.

## Repository layout

```text
github_release/
├── run.py
├── environment.yml
├── data_manifest.tsv
├── streaming_utils.py
├── GAT-TF/  GCN-TF/  HGAT-TF/  HGNN-TF/
└── GAT-diff/  GCN-diff/  HGAT-diff/  HGNN-diff/
```

This curated release excludes development backups, later VCC/DepMap experiments, locally held data, and pretrained checkpoints. The eight scripts are copies of the original model files with only absolute path configuration replaced by `AICELL_DATA_ROOT` and `AICELL_RESULTS_ROOT`. The source files in the parent model directory remain unchanged.

## Attribution

The diffusion implementation in `GAT-diff/gat_diffusion_new.py` was adapted from [Squidiff](https://github.com/siyuh/Squidiff), as noted in the original script. Cite He *et al.*, *Nature Methods* (2026), [doi:10.1038/s41592-025-02877-y](https://doi.org/10.1038/s41592-025-02877-y) when using that component. `LICENSE.SQUIDIFF` and `THIRD_PARTY_NOTICES.md` preserve its BSD 3-Clause attribution. No licence is asserted here for the full collection of original model scripts.

## Reproducibility notes

Report the exact processed input version, train/validation split, random seeds, checkpoint, and metric implementation with any paper result. `data_manifest.tsv` identifies the accession-to-filename mapping; it is a provenance manifest, not a download script.


## Figure reproduction

`figures/fig2/` contains only the three Python scripts used for the current Fig. 2 panels: the four-dataset radar chart (a), the graph-encoder comparison (b), and the SquiDiff-relative multi-gene comparison (c). The local `data.xlsx` and `squidiffdata.csv` are the source metric tables. From the repository root:

```bash
python figures/fig2/radar_chart_mean_runs_four_datasets.py
python figures/fig2/plot_confidence_composite_scores.py
python figures/fig2/plot_squidiff_embedding_gain_runs.py
```

`figures/fig3/gse208240/` contains the summary and IFIH1, CHD7 and SIRT1 panel scripts for Fig. 3a-b, with the corresponding gene-level source tables. `figures/fig3/gse247599/` contains the NFKBIA panel scripts and source table for Fig. 3c. `figures/fig3/gse229190/` contains the original TLR2 panel script and its archived paired gene-response table for Fig. 3d. Run the selected scripts from any working directory, for example:

```bash
python figures/fig3/gse208240/scripts/plot_01_summary.py
python figures/fig3/gse208240/scripts/plot_07_IFIH1.py
python figures/fig3/gse208240/scripts/plot_14_IFIH1_correlation.py
python figures/fig3/gse247599/scripts/plot_02_direction_quadrant.py
python figures/fig3/gse247599/scripts/plot_01_response_correlation.py
python figures/fig3/gse229190/plot_TLR2_gse208240_style.py
```

The CHD7 and SIRT1 scripts are in the same GSE208240 folder. The current Fig. 2 and Fig. 3 multi-panel layouts were assembled in Adobe Illustrator from the exported panels. These folders contain the underlying plot generators, not an Illustrator layout file. The TLR2 script is the original `plot_TLR2_gse208240_style.py` from the project run; only its absolute input and output paths were changed to package-relative paths. Its computed statistics match the archived metrics (Pearson r = 0.995370; all informative-gene direction agreement = 81.056%).

Only the current Fig. 2 and Fig. 3 panel scripts are included. Earlier figure variants and unrelated development plots are excluded.
