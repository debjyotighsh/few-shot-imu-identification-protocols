# ML-DSTA meta-learning study on Kaggle

The runs of evaluation_protocol.md, "Meta-learning study: does the inner loop earn its place?", on UCI HAR and
WISDM:

- the evaluation code, the same as on the laptop;
- `UCI HAR Dataset/` (the Inertial Signals, labels and subject files of the public UCI HAR dataset) and
  `Wisdm/WISDM_ar_v1.1_raw.txt` (the public WISDM v1.1 raw file);
- `models_in/`, the saved fold models of the reported ML-DSTA (`*_mldsta_*.pt`), scored without retraining (the
  no-inner-loop models, steps0, are scored on the laptop);
- `higher/`, the `higher` 0.2.1 package (Apache-2.0, LICENSE inside), so no internet is needed;
- `run_kaggle_meta.py`, which runs 9 of the 10 runs on two GPUs (all but steps0);
- `meta_study.ipynb`, the notebook that calls it.

Output: `/kaggle/working/meta_kaggle_out.zip`, with `results_audit/meta_<tag>.csv`, the validation scores
(`meta_<tag>_val.csv`), the supervised configuration chosen per fold (`meta_suptuned_choice.csv`), the logs (with
per-epoch loss, gradient norm and validation scores) and the new fold models. A run is complete at 66 `_done` rows
(30 UCI HAR + 36 WISDM test subjects).

Resuming: the runner stops itself at 11.3 h. Add the finished session's output as a second input and commit again.
Finished runs are skipped, finished folds are reloaded, and only what is missing is scored.
