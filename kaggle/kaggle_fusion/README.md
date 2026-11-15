# ML-DSTA fusion study on Kaggle

The runs of evaluation_protocol.md, "Fusion study: is DSTIM needed?", on UCI HAR and WISDM:

- the evaluation code, the same as on the laptop;
- `UCI HAR Dataset/` (the Inertial Signals, labels and subject files of the public UCI HAR dataset) and
  `Wisdm/WISDM_ar_v1.1_raw.txt` (the public WISDM v1.1 raw file);
- `higher/`, the `higher` 0.2.1 package (Apache-2.0, LICENSE inside), so no internet is needed;
- `run_kaggle_fusion.py`, which runs the 17 runs on two GPUs, longest first;
- `fusion_study.ipynb`, the notebook that calls it.

Output: `/kaggle/working/fusion_kaggle_out.zip`, with `results_audit/fusion_<tag>.csv`, their logs (with per-epoch
loss, gradient norm and validation scores) and the fold models. A run is complete at 66 `_done` rows (30 UCI HAR +
36 WISDM test subjects; `nograv` is UCI HAR only, 30).

Resuming: the runner stops itself at 11.3 h. Add the finished session's output as a second input and commit again.
Finished runs are skipped, finished folds are reloaded, and only what is missing is scored.
