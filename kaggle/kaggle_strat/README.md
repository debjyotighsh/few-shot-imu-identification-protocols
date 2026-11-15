# Activity-stratified non-overlapping sampling, on Kaggle

Scores conditions D-strat and F-strat (familiar or unseen distractors, non-overlapping with the same activity mix in
enrolment and queries) from the saved fold models of the paper, without
training (evaluation_protocol.md, "Activity-stratified non-overlapping sampling").

- UCI HAR and WISDM, 5 folds: ML-DSTA and the eleven baselines (12 runs).
- WISDM-2019, 10 folds: ML-DSTA seed 0; MC-CNN-GRU, C2, C3 and AMC-CNN with training seeds 0-2 (13 runs).

**Contents:** the evaluation code (hash-identical to the laptop's), UCI HAR, WISDM v1.1, the WISDM-2019 cache,
`higher/` (0.2.1, Apache-2.0), the saved fold models (`models_uw/`, `models_uw_mldsta/`, `models_w19/`,
`models_w19_mldsta/`), `run_kaggle_strat.py` and `strat_study.ipynb`.

**Checks built in:** the runner stops before anything runs if a model file is missing (strict_eval.py would otherwise
train a new model), and after each run it prints how many models were loaded and whether anything was trained.

**Output:** `/kaggle/working/strat_kaggle_out.zip` with `results_audit/st_<run>.csv` and logs. A run is complete at
66 (UCI HAR + WISDM) or 51 (WISDM-2019) `_done` rows. Settings: GPU T4 x2; the runner stops itself at 3.7 h.
