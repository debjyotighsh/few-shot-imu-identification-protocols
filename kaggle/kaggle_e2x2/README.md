# Full 2 x 2 decomposition of the protocol effect, on Kaggle

Scores conditions C, D, E and F (familiar or unseen distractors, random or non-overlapping support/query split) from
the saved fold models of the paper, without training (evaluation_protocol.md, "Full 2 x 2 decomposition of the
protocol effect: condition E").

- UCI HAR and WISDM, 5 folds: ML-DSTA and the eleven baselines (12 runs).
- WISDM-2019, 10 folds: ML-DSTA seed 0; MC-CNN-GRU, C2, C3 and AMC-CNN with training seeds 0-2 (13 runs).

**Contents:** the evaluation code (hash-identical to the laptop's), UCI HAR, WISDM v1.1, the WISDM-2019 cache,
`higher/` (0.2.1, Apache-2.0), the saved fold models (`models_uw/`, `models_uw_mldsta/`, `models_w19/`,
`models_w19_mldsta/`), `run_kaggle_e2x2.py` and `e2x2_study.ipynb`.

**Checks built in:** the runner stops before anything runs if a model file is missing (strict_eval.py would otherwise
train a new model), and after each run it prints how many models were loaded and whether anything was trained.

**Output:** `/kaggle/working/e2x2_kaggle_out.zip` with `results_audit/e2_<run>.csv` and logs. A run is complete at
66 (UCI HAR + WISDM) or 51 (WISDM-2019) `_done` rows. Settings: GPU T4 x2; the runner stops itself at 11.3 h.
