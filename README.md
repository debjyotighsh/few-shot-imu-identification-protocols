# Evaluation protocols for few-shot subject identification from wearable inertial sensors

Code, run scripts, per-fold results and analysis protocol for the paper

> *The Impact of Evaluation Protocols on Few-Shot Subject Identification from Wearable Inertial Sensors*
> (prepared for MDPI *Sensors*).

The study scores MDST-Net and eleven baselines (nine supervised encoders, ProtoNet and Matching Networks) on seven
datasets, under several evaluation conditions: subject-independent folds, seen or unseen distractors, overlapping or
non-overlapping windows, and support/query splits taken either over time or within each activity.

**Names.** The code, result files and protocol log use an earlier name for MDST-Net: `mldsta` or ML-DSTA. The code also
holds MAML and MADA, which the paper does not report.

## Contents

| Path | What it is |
|---|---|
| `strict_eval.py` | Main entry point. Trains every method per subject fold and scores all conditions of the protocol. |
| `data.py`, `protocol.py` | Dataset loaders and windowing; folds, episode sampling, scoring heads, metrics. |
| `mldsta_paper.py`, `models.py`, `fewshot.py`, `mada.py`, `augment.py`, `run_baselines.py`, `pso.py`, `smo.py` | MDST-Net and the baselines. |
| `*_analysis.py`, `inference.py`, `sensitivity_stats.py`, `stats_tests.py`, `top3_pairs.py` | Statistical analyses fixed in the protocol (mixed models with Holm correction, Bayesian correlated t-test, Wilcoxon). |
| `*_tables.py`, `reply_figures.py`, `fig_protocol_matched.py`, `decomp_table.py` | Regenerate the paper's LaTeX tables and figures from the result CSVs. |
| `run_*.ps1` | Laptop run scripts (Windows PowerShell) with the exact command lines used. |
| `run_kaggle_*.py`, `make_*_bundle.py`, `kaggle/` | Runs on Kaggle (2 x T4): runners, bundle builders, and each bundle's README and notebook. |
| `results_audit/` | Per-subject and per-fold result CSVs of every run reported in the paper. |
| `rev_*.py`, `dependence_*.py`, `seeds_*.py`, `head_*.py`, `fold_ranges.py` | Analyses added in December 2026 (see below). |
| `rev_kaggle_results/` | Per-subject results of the revision experiments R1-R9 (`part1`, `part2`) and their analysis (`analysis`). |
| `evaluation_protocol.md` | Dated record of the study design and the analysis decisions. Designs were written before their runs; entries that are post hoc or descriptive say so. |
| `requirements-kaggle.lock.txt` | Every package version of the Kaggle session of the revision experiments R1-R9, plus `higher`. |

## Setup

Python 3.10 (laptop runs) or 3.13 (Kaggle runs). With a CUDA build of PyTorch:

```bash
pip install -r requirements.txt
```

`requirements-kaggle.lock.txt` lists the exact versions of the R1-R9 runs (Python 3.13.16, PyTorch 2.11.0).

## Data

The datasets are not included. Download them from their sources and place them as below, or set the environment
variable `MLDSTIM_DATA` to another folder for the five datasets under `data/`.

| Dataset | Expected location | Source |
|---|---|---|
| UCI HAR | `UCI HAR Dataset/` (repository root) | UCI Machine Learning Repository, dataset 240 |
| WISDM v1.1 | `Wisdm/WISDM_ar_v1.1_raw.txt` | WISDM Lab, Fordham University |
| HHAR | `data/Activity recognition exp.zip` | UCI Machine Learning Repository, dataset 344 |
| RealWorld (HAR) 2016 | `data/realworld2016_dataset/` | University of Mannheim |
| MotionSense | `data/archive.zip` | MotionSense (Kaggle archive) |
| SGRD-390 | `data/SGRD-390/Dataset.zip` | From its authors (Abdulrahman et al., 2026) |
| WISDM-2019 | `data/WISDM2019/wisdm2019.zip` | UCI Machine Learning Repository, dataset 507 |

The slower loaders write a cache to `results_audit/cache_<dataset>.npz` on first use. SGRD-390 file names contain
participants' first names: the loader numbers participants 1-390 in folder order and keeps no name or folder code,
so neither the cache nor any result file holds one.

## Running

Main comparison on UCI HAR and WISDM (5 subject folds, 100 episodes per test subject):

```bash
python strict_eval.py --datasets uci,wisdm --methods mldsta,protonet,matching,mccnngru --subject-folds 5 --max-folds 5 --episodes 100 --out results_audit/main.csv
```

The command lines of every reported run are in the `run_*.ps1` scripts, in the `run_kaggle_*.py` runners and in
`evaluation_protocol.md`. `python strict_eval.py --help` lists all options; the module docstring describes the
conditions (A-H, the controls and the SGRD-390 conditions).

Seeds: the subject permutation uses seed 42; each fold and each test subject's episodes use `42 + 1000u`, where `u`
is the fold's first test subject (or the test subject), so every method scores the same episodes. Results on GPU
can still differ slightly between library versions.

## Reproducing the tables and figures

The result CSVs of all reported runs are in `results_audit/`, so the analyses and tables can be rebuilt without
training. For example:

```bash
python sensitivity_stats.py
```

```bash
python reply_tables.py --out paper/revision_tables.tex
```

Setting `MATCHED_SPLIT=1` makes `reply_tables.py`, `sensitivity_stats.py` and `top3_tables.py` use the
activity-matched split (conditions D<sub>s</sub>, F<sub>s</sub>, H<sub>s</sub>), as in the paper's main tables.

## Analyses added in December 2026

| Analysis | Scripts | Results |
|---|---|---|
| Correction for overlapping training folds, leave-one-fold-out, range of assumed correlations | `dependence_sensitivity.py`, `dependence_folds.py`, `fold_ranges.py`, `rev_rho_range.py`, `rev_sgrd_supp.py` | `results_audit/dependence_*`, `fold_ranges.csv`, `rev_rho_range*` |
| Training-seed repeats (UCI HAR, WISDM) | `run_kaggle_seeds.py`, `make_seeds_bundle.py`, `seeds_analysis.py`, `seeds_folds.py` | `results_audit/seeds_*` |
| Revision experiments R1-R9 | `run_kaggle_rev.py`, `make_rev_bundle.py`, `rev_analysis.py`, `rev_supp_tables.py` | `rev_kaggle_results/` |
| All 66 method pairs; SGRD-390 on the conventional condition's subjects | `rev_checks_1223.py`, `rev_pairs_extra.py` | `results_audit/rev_allpairs_corr_*`, `rev_sgrd351_*` |
| Cosine and tuned-ridge heads | `head_study/`, `head_local_analysis.py`, `head_analysis.py` | `results_audit/head_local/` |
| Ablation, budget, epochs, environment, fold ranges, figures | `rev_ablation_main.py`, `rev_budget_steps.py`, `rev_epochs.py`, `rev_environment.py`, `rev_fold_cells.py`, `rev_s10_halves.py`, `rev_halves_2x2.py`, `rev_figures.py` | `results_audit/rev_*.csv` |

For example, this rebuilds every read-out of R1-R9 from the per-subject results:

```bash
python rev_analysis.py rev_kaggle_results
```

- R1-R9 used `kaggle/kaggle_rev/strict_eval.py`: the top-level `strict_eval.py` plus conditions and options that are
  off by default. To rerun them, make a folder `kaggle_rev/` with that file and the other top-level modules.
- `head_study/` needs the top-level modules, the data and the saved models beside it.
- `make_*_bundle.py`, `head_study/head_local.py` and `rev_epochs.py` need the saved models, and `rev_budget_steps.py`
  needs the datasets. Their results are included.

## Notes

- The Kaggle bundles (`make_*_bundle.py`) copy the evaluation code and check it is byte-identical to the
  top-level files. In this repository the absolute dataset paths in `strict_eval.py` were replaced by
  `MLDSTIM_DATA`, and other scripts had local folder paths replaced by `paper/` or by the script's own folder.
  `rev_fold_cells.py` imports the top-level `strict_eval.py` instead of its bundle copy. No other code was changed from
  the version that produced the results.
- Saved models (`.pt`, about 2.5 GB) are not included.

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## Licence

MIT, see `LICENSE`. The datasets keep their own licences and terms of use.
