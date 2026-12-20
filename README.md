# PRX-VC

Implementation and trained checkpoints for **PRX-VC**, a prototype-routed electricity-load forecasting model with **dilated causal residual correction (DCRC)** and **variational context-modulated gating (VCMG)**.

PRX-VC retains the prototype-routed edRVFL backbone of [PRX-Net](https://doi.org/10.1016/j.compeleceng.2026.111557). DCRC estimates six signed residuals from the observed load-weather sequence. VCMG combines a conditional latent representation, horizon embeddings, and completed-forecast error evidence to weight those residuals. Inference uses the latent mean and produces one deterministic load forecast for each horizon.

## Architecture

![PRX-VC architecture](figures/architecture.png)

[Vector diagram](figures/architecture.pdf) · [Editable LaTeX source](figures/architecture.tex)

## Installation

~~~bash
conda create -n prx-vc python=3.12 -y
conda activate prx-vc
pip install -r requirements.txt
~~~

The tested package versions are recorded in [environment/tested.json](environment/tested.json). CUDA is used when available; CPU inference is also supported.

## Reproduce Chapter 5 results

~~~bash
python reproduce.py
~~~

The command downloads the versioned data and checkpoint bundles when needed, runs PRX-VC for TEN, CENT, and SE, and generates the regional and average result tables, ablation tables, horizon curves, six-horizon forecast traces, and Wilcoxon–Holm analysis. The checkpoint outputs are checked against the supplied numerical references.

PRX-VC and its DCRC ablation run from the supplied trained weights. Comparisons use the supplied benchmark scores and reference forecasts. Other forecasting-model implementations and checkpoints are outside this repository.

| Region | RMSE (MW) ↓ | MAE (MW) ↓ | MAPE (%) ↓ | R² ↑ | NRMSE (%) ↓ | NMAE (%) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TEN | 481.79 | 359.73 | 1.94 | 0.9854 | 2.6536 | 1.9813 |
| CENT | 917.44 | 617.26 | 1.84 | 0.9780 | 2.9382 | 1.9769 |
| SE | 700.10 | 525.61 | 1.94 | 0.9852 | 2.6152 | 1.9634 |
| Regional arithmetic mean | 699.78 | 500.87 | 1.91 | 0.9829 | 2.7357 | 1.9739 |

RMSE and MAE use MW. Normalized errors divide by the supplied training-target mean. Regional mean rows average the three regional metrics. Statistical tests pair 18 region–horizon units and apply Holm correction within each metric across six comparisons.

To select CPU execution or another output directory,

~~~bash
python reproduce.py --device cpu --output outputs/cpu_results
~~~

## Predict

~~~bash
python predict.py
python predict.py --region TEN
~~~

Each region uses 96 historical hourly observations with 11 variables to forecast six future hours. The supplied train, validation, and test splits contain 5,830, 714, and 715 windows per region. Input and target scalers use the training partition.

The gate issues each prediction before using its target. Its error memories update only after a forecast window completes. The six-hour evaluation stride ensures that these targets are available at the next origin. Validation forecasts initialize the test error memories; fitted weights remain fixed. The initial memories are reconstructed by inference, rather than loaded from test forecasts.

## Train

~~~bash
python train.py --region all --output training_runs/PRX-VC
~~~

The staged training command fits the randomized backbone, fits DCRC to training residuals, constructs expanding-prefix training forecasts, pretrains the conditional variational encoder and decoder, and fits VCMG while keeping the backbone and DCRC fixed.

DCRC uses a maximum of 60 epochs with patience 10. Context pretraining and VCMG fitting each use a maximum of 500 epochs with patience 10. Validation selects checkpoints; test targets do not enter fitting or checkpoint selection. Configurations contain the regional gate settings and the shared optimizer settings. Each of the three cross-fitting folds fits its own prefix-only scalers and forecasts the following training block.

~~~bash
python predict.py --checkpoint-dir training_runs/PRX-VC
~~~

The training output folder must be empty. Included checkpoints remain unchanged.

To fit only VCMG from the supplied context initialization, fixed backbone and DCRC, and chronological cross-fit forecasts,

~~~bash
python train.py --region TEN --stage gate --output training_runs/gate
~~~

## Files and outputs

| Path | Contents |
|---|---|
| src/prx_vc/ | DCRC, VCMG, inference, staged training and reporting |
| src/prr_edrvfl_core.py | Prototype-routed randomized backbone |
| configs/ | Regional fixed configurations |
| checkpoints/ | Backbone, DCRC, VCMG, context initialization and scalers |
| data/ | Normalized regional windows, metadata and training cross-fit forecasts |
| benchmark_reference/ | Comparison metrics and reference forecast arrays |
| training_metadata/ | Recorded training curves and chronological fold definitions |
| outputs/Results_Final/Tables/ | Regional, average, horizon and statistical CSV/LaTeX tables |
| outputs/Results_Final/Figures/ | Architecture, horizon, forecast and significance PDFs |
| outputs/Results_Final/predictions/ | Fresh PRX-VC and DCRC forecasts, targets and gate weights |
| outputs/Results_Final/verification.json | Numerical verification report |

For private-repository downloads, install GitHub CLI and authenticate with `gh auth login`.

Large data and checkpoint files are distributed in the [v1.0.0 release](https://github.com/L-A-Sandhu/PRX-VC/releases/tag/v1.0.0). The repository manifest records every artifact size and SHA-256 digest. The entry points restore the artifacts automatically.

## Checks

~~~bash
python scripts/check_artifacts.py
python -m unittest discover -s tests -v
~~~

Checks cover artifact integrity, causal filtering, causal gate-state updates, deterministic latent-mean inference, finite training gradients and randomized-backbone fitting.

## Data and related work

The benchmark contains Tennessee, Central and Southeast regional load with meteorological and calendar variables. Regional metadata records the normalization constants, variable order, chronological partitions and window definitions. Public data sources are the [US Energy Information Administration](https://www.eia.gov/electricity/gridmonitor/) and [National Solar Radiation Database](https://nsrdb.nrel.gov/).

The retained backbone is associated with the [PRX-Net publication](https://doi.org/10.1016/j.compeleceng.2026.111557). PRX-VC is the model evaluated in Chapter 5. See [CITATION.bib](CITATION.bib) for the related published method and [NOTICE](NOTICE) for attribution.
