# Own-query identification scores, on Kaggle

Re-scores the reported episodes from the saved fold models with only the test subject's own queries
(evaluation_protocol.md, "Own-query identification scores"). Nothing is trained.

- SGRD-390, 5 folds: S-5-own, S-5-k1-own and S-50-own, ML-DSTA (one run per fold) and the eleven baselines.
- UCI HAR and WISDM, 5 folds: F-own and H-gait-k1-own, all twelve methods.

**Contents:** the evaluation code (hash-identical to the laptop's), UCI HAR, WISDM v1.1, the anonymised SGRD-390
cache (subjects numbered 1-390; no names), `higher/` (0.2.1, Apache-2.0), the saved fold models (`models_sg/`,
`models_sg_mldsta/`, `models_uw/`, `models_uw_mldsta/`), `run_kaggle_own.py` and `own_study.ipynb`.

**Checks built in:** the runner stops before anything runs if a model file is missing, and after each run it prints
how many models were loaded and whether anything was trained.

**Output:** `/kaggle/working/own_kaggle_out.zip` with `results_audit/ow_<run>.csv` and logs. Complete at 78 (one
SGRD-390 fold), 390 (SGRD-390) or 66 (UCI HAR + WISDM) `_done` rows. GPU T4 x2; the runner stops itself at 11.3 h,
and a second session is expected.
