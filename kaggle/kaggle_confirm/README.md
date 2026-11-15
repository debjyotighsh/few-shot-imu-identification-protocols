# New method study, confirmatory stage, on Kaggle (WISDM-2019)

The runs of evaluation_protocol.md, "New method study, confirmatory stage on WISDM-2019". They use the WISDM
Smartphone and Smartwatch Activity and Biometrics Dataset (phone, accelerometer and gyroscope), which was not used to
design any method.

**Setup:**
- 10 subject-independent folds, 100 episodes per test subject.
- Unseen distractors and non-overlapping enrolment and query windows.

**Two passes per method and seed:**
- **Standard pass:** conditions A, B, C, D, F, H-har-k1 and H-gait-k1. The fold models are saved.
- **Activity-aware pass:** conditions D, F, H-gait-k1 and H-gait-k5 at alpha 0, 0.25, 0.5, 0.75 and 1, on test and
  validation subjects. It reuses the saved fold models.

**Methods:**
- C0 (MC-CNN-GRU), C2, C3 and AMC-CNN: training seeds 0, 1 and 2.
- ML-DSTA: seed 0, standard pass only.

Macro F1, precision and recall are recorded throughout.

**Contents:**
- the evaluation code (hash-identical to the laptop's);
- `results_audit/cache_wisdm19.npz`: the windows built by `data.load_wisdm19` from the public dataset, with subjects
  identified by their public ids, 1600-1650;
- `higher/` (0.2.1, Apache-2.0);
- `run_kaggle_confirm.py` and `confirm_study.ipynb`.

**Output:** `/kaggle/working/confirm_kaggle_out.zip`. It holds `results_audit/cf_<run>.csv`, `cf_<run>_prf.csv`,
`cf_<run>_val.csv`, the logs and the fold models. A run is complete at 51 `_done` rows.

**Resuming:** the runner stops itself at 11.3 h. Add the finished session's output as a second input and commit
again. Finished runs are skipped, finished folds are reloaded, and only what is missing is scored.
