# New method study (development stage) and SGRD-390 seed test on Kaggle

The runs of evaluation_protocol.md, "New method study, development stage, with the SGRD-390 seed test":

- **UCI HAR and WISDM** (5 folds, 100 episodes; conditions D, F, H-gait-k1, H-gait-k5; activity-aware scoring at
  alpha 0, 0.25, 0.5, 0.75 and 1; test and validation subjects). Three candidates, each with training seeds 0, 1
  and 2:
  - C0: MC-CNN-GRU;
  - C2: MC-CNN-GRU with a Fourier stream and a consistency loss;
  - C3: MC-CNN-GRU with a consistency loss between two augmented views.

  C1 is C0 with activity-aware scoring, so it needs no run of its own.
- **SGRD-390** (5 folds, 100 episodes; conditions S-5 and S-5-k1): ML-DSTA, MC-CNN-GRU, AMC-CNN, C2 and C3, each
  with training seeds 0, 1 and 2.

Every run records macro F1, precision and recall per episode as well as accuracy (`--prf`).

Contents:
- the evaluation code (hash-identical to the laptop's);
- `UCI HAR Dataset/` and `Wisdm/WISDM_ar_v1.1_raw.txt`;
- `results_audit/cache_sgrd.npz`, the anonymised SGRD-390 cache: participants are numbers only, with no names or
  folder codes;
- `higher/` (0.2.1, Apache-2.0);
- `run_kaggle_newmodel.py` and `newmodel_study.ipynb`.

Output: `/kaggle/working/newmodel_kaggle_out.zip`, with `results_audit/nm_<run>.csv`, `nm_<run>_prf.csv`,
`nm_<run>_val.csv`, the logs and the fold models. A run is complete at 66 `_done` rows (UCI HAR and WISDM) or 390
(SGRD-390).

Resuming: the runner stops itself at 11.3 h. Add the finished session's output as a second input and commit again.
Finished runs are skipped, finished folds are reloaded, and only what is missing is scored.
