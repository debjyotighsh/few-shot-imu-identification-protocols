# ML-DSTA self-inclusion check on Kaggle

The runs of evaluation_protocol.md, "Self-inclusion check: leave-one-out prototypes in the inner loop", on UCI HAR
and WISDM:

- the evaluation code, the same as on the laptop (with `--loo-inner`);
- `UCI HAR Dataset/` (the Inertial Signals, labels and subject files of the public UCI HAR dataset) and
  `Wisdm/WISDM_ar_v1.1_raw.txt` (the public WISDM v1.1 raw file);
- `models_in/`, the saved fold models of the reported ML-DSTA (`*_mldsta_*.pt`), for the test-time run;
- `higher/`, the `higher` 0.2.1 package (Apache-2.0, LICENSE inside), so no internet is needed;
- `run_kaggle_loo.py`, which runs the four runs on two GPUs;
- `loo_study.ipynb`, the notebook that calls it.

Runs: looR_uci and looR_wisdm (meta-trained with leave-one-out prototypes, scored with them), looT (the reported
models, adapted with leave-one-out prototypes) and looRstd (the looR models, standard adaptation; it waits for both
looR runs).

Output: `/kaggle/working/loo_kaggle_out.zip`, with `results_audit/loo_<run>.csv`, the logs (with per-epoch loss and
validation scores for looR) and the new fold models in `results_audit/loo_models/`. Complete at 30 `_done` rows for
looR_uci, 36 for looR_wisdm and 66 for looT and looRstd.

Resuming: the runner stops itself at 11.3 h. Add the finished session's output as a second input and commit again.
Finished runs are skipped, finished folds are reloaded, and only what is missing is scored.
