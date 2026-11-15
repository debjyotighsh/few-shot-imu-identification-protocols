# SGRD-390 folds on Kaggle

The code and data of the SGRD-390 run (evaluation_protocol.md, "Folds on Kaggle"):

- the evaluation code, unchanged from the laptop run;
- `results_audit/cache_sgrd.npz`, the windowed signals with participants as integers 1 to 390 (no names);
- `higher/`, the `higher` 0.2.1 package (Apache-2.0, LICENSE inside), so no internet is needed;
- `run_kaggle.py`, which runs one fold per GPU;
- `sgrd_folds_2_4.ipynb`, the notebook for session 2 (folds 2 and 4). `sgrd_folds_3_5.ipynb` ran session 1.

Output: `/kaggle/working/sgrd_kaggle_out.zip`, with `results_audit/sgrd_k<fold>.csv`, their logs and the trained
models. Each fold is complete at 936 `_done` rows (12 methods x 78 subjects). Each log starts with the torch,
CUDA, numpy, scipy and scikit-learn versions (version 3).

Resuming (version 2 on): the runner stops itself at 11.3 h. Add the finished session's output as a second input and
commit again. Rows from the earlier session are kept, the saved models are loaded, and only the missing
(subject, condition) pairs are scored (`strict_eval.py --resume-partial`).
