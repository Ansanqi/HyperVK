# HyperVK

**Hypergraph-conditioned diffusion for modelling single-cell responses to genetic perturbations**

HyperVK uses similarities among cells to reconstruct single-cell gene expression profiles after genetic perturbation. A two-layer hypergraph neural network encodes groups of cells with similar expression patterns. HyperVK then averages the cell embeddings within each perturbation group and uses the resulting vector to guide the diffusion model during denoising.

## Overview

[![HyperVK architecture showing cell neighbourhoods, perturbation-specific pooling and the conditional diffusion model](overview.png)](overview.png)

**a** Each hyperedge connects a cell to its nearest neighbours. **b** The model learns to reverse the gradual addition of noise to gene expression profiles. **c** At each denoising step, the network combines the noisy profile, the perturbation context and the diffusion timestep to estimate the noise for each gene.

[Run the CPU tutorial](tutorial.ipynb) · [Explore virtual knockouts in VKDB](https://vkdb.splicedb.net/) · [View the model code](HGNN-diff/HGNN_diff.py)

## Getting started

This repository includes HyperVK (`HGNN-diff`), seven related graph models, and the source tables and scripts for Figures 2 and 3. Run the commands below from the directory containing `run.py`.

| Goal | Required inputs | Start here |
| --- | --- | --- |
| Run a small prediction on CPU | Included K562 example | [Tutorial](tutorial.ipynb) |
| Recreate the figure panels and check their values | Tables included under `figures/` | [Plotting environment](#plotting-environment) |
| Train and evaluate any of the eight models | Processed H5 files listed in [data_manifest.tsv](data_manifest.tsv) | [Training environment](#training-environment) |

## Minimal CPU prediction

The [executed notebook](tutorial.ipynb) estimates the change in mean expression after MED12 perturbation relative to a non-targeting control. You can inspect the saved table and plot in GitHub or rerun all cells locally. Use Python 3.12 and start in this directory.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```bash
python -m pip install -r requirements-demo.txt
python -m pip check
python -m ipykernel install --user --name hypervk --display-name "Python (HyperVK)"
python -m jupyterlab tutorial.ipynb
```

Choose **Python (HyperVK)** and **Run All**. For a terminal-only run, use `python demo.py` after installing the requirements. Both routes call the same [training and sampling functions](demo.py). The example needs no GPU, GEO files or pretrained weights.

| Step | Inputs and outputs |
| --- | --- |
| Fit | Use 64 cells per condition, 16 response genes, 600 optimizer steps and seed 42. Save weights and training contexts to `results/demo/tiny_hgnn.pt`. |
| Predict | Reload the checkpoint and sample 128 profiles per condition from noise with seed 123. Compute MED12 minus control for each gene. |
| Evaluate | Compare with means from 26 held-out cells per condition. Write `results/demo/predictions.csv`. The notebook also saves `results/demo/response.png`. |

To repeat inference after the first run, use

```bash
python -c "from demo import OUT, predict; print(predict(OUT / 'tiny_hgnn.pt'))"
```

**Reference run.** Python 3.12.6 and PyTorch 2.11.0 on CPU yielded a mean absolute error of **0.31508** across 16 expression changes. See the [reference table](examples/expected_predictions.csv). Floating-point results can vary across platforms. The checkpoint is specific to these 16 genes and two training conditions. The validation split tests held-out cells for a known target. See [full training](#training-environment) for the larger workflow.

**Data source.** The [example panel](examples/k562_panel.csv) comes from the processed Replogle K562 training support set (`k562.h5`). See [Replogle et al., Cell (2022)](https://doi.org/10.1016/j.cell.2022.05.013). We used a stratified mini-split prepared with seed 42, took the first 64 training and 26 validation rows per condition, and selected the 16 genes with highest training variance from 18,080 genes. The CSV retains the supplied expression scale and omits cell identifiers. The MIT license applies to project code. Source data retain their original terms.

## Plotting environment

The plotting scripts run on CPU. For a standalone installation, create a Python 3.12 environment and install the packages used for the figure check. If you already installed the training environment below, you can use it for plotting too.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```bash
python -m pip install -r requirements-figures.txt
python -m pip check
```

## Reproduce Figure 2

The commands below generate panels **a**, **b** and **c**, in order. Outputs appear beside the scripts in `figures/fig2/`. Each script exports PDF, SVG, PNG, TIFF and CSV files.

```bash
python figures/fig2/radar_chart_mean_runs_four_datasets.py
python figures/fig2/plot_confidence_composite_scores.py
python figures/fig2/plot_squidiff_embedding_gain_runs.py
```

| Panel | Source and calculation | Output filename prefix |
| --- | --- | --- |
| 2a | `data.xlsx` supplies four datasets. The script ranks five model means for each metric and maps the ranks to scores from 1 (best) to 0 (worst). State has four runs and the other models have five each. | `Figure_A_mean_runs_four_datasets_radar` |
| 2b | The script uses all 12 models in `data.xlsx` to set each dataset's metric ranges. It averages six direction-adjusted min–max scores per run and displays the eight graph models. | `Figure_C_graph_models_composite_scores_CI` |
| 2c | The script normalizes each metric across six models and five runs in `squidiffdata.csv`. Gain in percentage points equals 100 times the difference between a run's score and the mean SquiDiff score for that metric. | `Figure_C_squidiff_embedding_gain_runs` |

All three panels treat lower MSE and MAE as better. The other four metrics are R², Pearson correlation (P), AUPRC and direction agreement (DirAgr). In panels 2b and 2c, points represent runs and error bars show 95% t intervals. The original output filenames for both bar charts start with `Figure_C`.

**Check the regenerated tables.** In the panel 2b `_summary.csv`, the `HGNN+diff` mean composite scores round to 0.959542 for AIVC, 0.951577 for Replogle, 0.962115 for PerturbBase and 0.913352 for scPerturbBase. In the panel 2c `_summary.csv`, the `HGNN-Diffusion` row for DirAgr has a mean gain of 36.114804 percentage points.

## Reproduce Figure 3

The scripts read archived pseudobulk expression changes relative to controls. Each dataset folder contains its own `source_data/` and receives a `figures/` directory with the generated PDF, SVG and PNG files.

**Panels 3a and 3b** use GCN-Diffusion on GSE208240. The first command draws the 14-target summary. Each pair of subsequent commands draws a direction plot and a correlation plot for one target.

```bash
python figures/fig3/gse208240/scripts/plot_01_summary.py
python figures/fig3/gse208240/scripts/plot_07_IFIH1.py
python figures/fig3/gse208240/scripts/plot_14_IFIH1_correlation.py
python figures/fig3/gse208240/scripts/plot_02_CHD7.py
python figures/fig3/gse208240/scripts/plot_09_CHD7_correlation.py
python figures/fig3/gse208240/scripts/plot_03_SIRT1.py
python figures/fig3/gse208240/scripts/plot_10_SIRT1_correlation.py
```

**Panel 3c** uses GCN-Diffusion on GSE247599. **Panel 3d** uses HGNN-Diffusion on GSE229190. The last command generates both TLR2 plots.

```bash
python figures/fig3/gse247599/scripts/plot_02_direction_quadrant.py
python figures/fig3/gse247599/scripts/plot_01_response_correlation.py
python figures/fig3/gse229190/plot_TLR2_gse208240_style.py
```

**Check the plotted statistics.** The Pearson correlations below compare observed and model-derived changes across response genes. The top 100 are selected by absolute observed change. Overall direction agreement uses genes with nonzero changes in both vectors.

| Panel | Target | Response genes | Pearson r | Top-100 direction agreement |
| --- | --- | ---: | ---: | ---: |
| 3b | IFIH1 | 17,896 | 0.305 | 93% |
| 3b | CHD7 | 17,896 | 0.492 | 91% |
| 3b | SIRT1 | 17,896 | 0.481 | 91% |
| 3c | NFKBIA | 18,076 | 0.303 | 87% |
| 3d | TLR2 | 32,284 | 0.995 | 100% |

For TLR2, the [archived run notes](figures/fig3/gse229190/source_data/GSE229190_TLR2_HGNN_diff_gse208240_style_metrics.json) describe denoising observed expression profiles. The reported correlation measures reconstruction of the measured response. The pooled direction agreement is 81.056% across 24,551 informative genes.

Together the 13 commands produce 14 panels. The authors assembled the final page layouts in Adobe Illustrator. The repository provides the individual panel generators.

## Training environment

Use Conda to create the Python 3.11 training environment from [environment.yml](environment.yml). Run the checks after activation.

```bash
conda env create -f environment.yml
conda activate aicell-models
python -m pip check
python -c "import anndata, h5py, matplotlib, numpy, openpyxl, pandas, psutil, scipy, seaborn, sklearn, torch, tqdm"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python run.py --help
```

The last value in the PyTorch check indicates whether CUDA is available. HGNN-Diffusion selects CUDA when available and falls back to CPU otherwise. For GPU installations, use a [PyTorch build compatible with the host](https://pytorch.org/get-started/locally/). The training scripts were developed for Linux GPU systems.

### Prepare the inputs

The [manifest](data_manifest.tsv) lists 13 processed H5 files. Place them under `data/GEO/` or pass the parent directory of `GEO/` to `--data-root`. Keep the filenames exactly as listed, including `GSE221578_perturbseq_standardized.h5`.

The streaming loader expects a cell-by-gene matrix in `X` (dense or CSR), gene identifiers in `var/_index`, and perturbation labels in `obs/gene` or `obs/target_gene`. It aligns files on the intersection of gene identifiers. The release excludes raw-to-H5 conversion, the processed training data and pretrained checkpoints.

```bash
python run.py HGNN-diff --data-root ./data --check-data
```

Expect 13 lines marked `OK`. The check verifies file presence only. A missing input produces `MISSING` and a nonzero exit code. The training entry point skips missing files, which can change the shared gene set and split.

### Train and evaluate

```bash
python run.py HGNN-diff --data-root ./data --results-root ./results
```

For an existing Windows data directory, an equivalent command is `python run.py HGNN-diff --data-root "D:/path/to/cell_data" --results-root ./results`. To run another configuration, replace `HGNN-diff` with the exact identifier in the table. Follow a link to inspect the corresponding model script.

| Graph encoder | Transformer head | Diffusion head |
| --- | --- | --- |
| GAT | [GAT-TF](GAT-TF/GAT-TF.py) | [GAT-diff](GAT-diff/GAT-diff.py) |
| GCN | [GCN-TF](GCN-TF/GCN-TF.py) | [GCN-diff](GCN-diff/GCN-diff.py) |
| HyperGAT | [HGAT-TF](HGAT-TF/HGAT_TF.py) | [HGAT-diff](HGAT-diff/HyperGAT-diff.py) |
| HGNN | [HGNN-TF](HGNN-TF/HGNN-TF.py) | [HGNN-diff](HGNN-diff/HGNN_diff.py) |

Keep [streaming_utils.py](streaming_utils.py) and the `GAT-diff/` folder in place. The other diffusion models import utilities from `gat_diffusion_new.py`.

**HGNN-Diffusion defaults.** The loader splits cells within perturbation groups using seed 42 and a target validation fraction of 20%. Singleton groups stay in training. The model trains for 10 epochs with batch size 128, AdamW, learning rate 0.0002, weight decay 0.0001 and a linear schedule of 1,000 diffusion steps. Training initialization and diffusion noise can vary across runs.

**Evaluation.** The script samples up to 500 cells per split. It builds the hypergraph from measured expression and initializes denoising with a noisy copy of that expression. The metrics describe conditional reconstruction. This split allows a perturbation to appear in both training and validation.

### Find the outputs

The example writes timestamped files under `results/HGNN-diff/`. Match files from one run by their shared timestamp.

| File pattern | Contents |
| --- | --- |
| `results_*.csv` | One row per run with training and validation metrics, cell counts and gene counts |
| `hgnn_metrics_*.txt`, `hgnn_training_info_*.txt` | Evaluation details, device and training settings |
| `hgnn_model_final_*.pt` | Final model state, perturbation names, gene count, metrics and loss history |
| `hgnn_loss_curve_*.png`, `hgnn_metrics_*.png`, `hgnn_auprc_curve_*.png` | Training and evaluation plots |

For a new run, start with `val_R2`, `val_Pearson`, `val_MSE`, `val_MAE`, `val_AUPRC` and `val_Diragr` in the results CSV. Keep each run's inputs, split, environment and checkpoint together.

### Scope of reproduction

The GEO training example produces a new run on the supplied files. Figures 2 and 3 read separate archived benchmark and response tables. A full rerun from raw data would also require the original benchmark splits, external baseline runs, preprocessing and prediction workflows, and matching checkpoints. The figure commands reproduce the reported summaries from the supplied tables independently of training.

## License and attribution

Original HyperVK code is available under the [MIT License](LICENSE). The diffusion implementation in [GAT-diff.py](GAT-diff/GAT-diff.py) includes code adapted from [SquiDiff](https://github.com/siyuh/Squidiff), covered by the [BSD 3-Clause terms](LICENSE.SQUIDIFF). See [third-party notices](THIRD_PARTY_NOTICES.md) and the [SquiDiff paper](https://doi.org/10.1038/s41592-025-02877-y). Dataset and publication rights remain with their respective holders.
