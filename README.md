# Evaluation protocols for few-shot subject identification from wearable inertial sensors

Code, run scripts, per-fold results and analysis protocol for the paper

> *The Impact of Evaluation Protocols on Few-Shot Subject Identification from Wearable Inertial Sensors:
> A Twelve-Method Study on Six Datasets* (submitted to MDPI *Sensors*).

The study scores ML-DSTA and eleven baselines (supervised encoders, ProtoNet, Matching Networks, MAML, MADA and others)
under several evaluation conditions: subject-independent folds, seen or unseen distractors, overlapping or
non-overlapping windows, and support/query splits taken either over time or within each activity.

## Contents

| Path | What it is |
|---|---|
| `strict_eval.py` | Main entry point. Trains every method per subject fold and scores all conditions of the protocol. |
| `data.py`, `protocol.py` | Dataset loaders and windowing; folds, episode sampling, scoring heads, metrics. |
| `mldsta_paper.py`, `models.py`, `fewshot.py`, `mada.py`, `augment.py`, `run_baselines.py`, `pso.py`, `smo.py` | ML-DSTA and the baselines. |
| `*_analysis.py`, `inference.py`, `sensitivity_stats.py`, `stats_tests.py`, `top3_pairs.py` | Statistical analyses fixed in the protocol (mixed models with Holm correction, Bayesian correlated t-test, Wilcoxon). |
| `*_tables.py`, `reply_figures.py`, `fig_protocol_matched.py`, `decomp_table.py` | Regenerate the paper's LaTeX tables and figures from the result CSVs. |
| `run_*.ps1` | Laptop run scripts (Windows PowerShell) with the exact command lines used. |
| `run_kaggle_*.py`, `make_*_bundle.py`, `kaggle/` | Runs on Kaggle (2 x T4): runners, bundle builders, and each bundle's README and notebook. |
| `results_audit/` | Per-subject and per-fold result CSVs of every run reported in the paper. |
| `evaluation_protocol.md` | Dated record of the study design and every analysis decision, written before each run. |

## Setup

Python 3.10 (laptop runs) or 3.13 (Kaggle runs). With a CUDA build of PyTorch:

```bash
pip install -r requirements.txt
```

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

## Notes

- The Kaggle bundles (`make_*_bundle.py`) copy the evaluation code and check it is byte-identical to the
  top-level files. In this repository the absolute dataset paths in `strict_eval.py` were replaced by
  `MLDSTIM_DATA`, and other scripts had local folder paths replaced by `paper/`; no other code was changed from the
  version that produced the results.
- Saved models (`.pt`, about 2.5 GB) are not included.

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## Licence

MIT, see `LICENSE`. The datasets keep their own licences and terms of use.
