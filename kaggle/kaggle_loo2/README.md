# ML-DSTA self-inclusion check on Kaggle: rerun of the retrained runs

Session 1 (`kaggle_loo.zip`) produced valid test-time results (looT) but its retrained runs had a NaN meta-gradient
when a k-means sub-center held a single window (evaluation_protocol.md, "Kaggle session 1 outcome and a bug"). This
bundle holds the fixed code and reruns only the retrained runs, under new names:

- looR2_uci, looR2_wisdm: the identification encoder meta-trained with leave-one-out prototypes, scored with them;
- looR2std: the looR2 models scored with the standard adaptation; it waits for both looR2 runs.

Contents: the evaluation code (hash-identical to the laptop's), `UCI HAR Dataset/`, `Wisdm/WISDM_ar_v1.1_raw.txt`,
`higher/` (0.2.1, Apache-2.0), `run_kaggle_loo2.py` and `loo2_study.ipynb`.

Use a new notebook with this dataset as the only input. Do not attach session 1's output: this runner uses new file
names, so it would not be resumed by mistake, but it is not needed.

Output: `/kaggle/working/loo2_kaggle_out.zip`, with `results_audit/loo2_<run>.csv`, the logs and the fold models in
`results_audit/loo2_models/`. Complete at 30 `_done` rows for looR2_uci, 36 for looR2_wisdm and 66 for looR2std.
