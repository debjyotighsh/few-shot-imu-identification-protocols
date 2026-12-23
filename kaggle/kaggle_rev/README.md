# Revision experiments R1-R9, on Kaggle
Runs defined in evaluation_protocol.md, "Revision experiments R1-R9" (fixed 2026-12-16): held-out time blocks (R1),
controls on the activity-matched split and paired Walk -> other (R2, R3, R8), SGRD-390 fold 1 in this environment (R4),
WISDM-2019 one-factor variants (R5), position- and device-matched F (R7), gravity removal and gravity-frame rotation
(R9). R6 needs no GPU.

**Contents:** `strict_eval.py` and its modules (`kaggle_rev/`: the reported code plus opt-in conditions and flags;
reported conditions give identical rows), `higher/` (0.2.1, Apache-2.0), UCI HAR, WISDM v1.1, the caches in
`results_audit/` (SGRD-390 anonymised: subjects numbered 1-390, no names; WISDM-2019; HHAR; RealWorld; MotionSense),
the saved fold models the scoring-only runs load (`models_uw/`, `models_uw_mldsta/`, `models_grp_mldsta/`),
`run_kaggle_rev.py` and two notebooks, `rev_part1.ipynb` and `rev_part2.ipynb` (one Kaggle notebook each; they
can run at the same time).

**Output:** `/kaggle/working/rev_kaggle_out_part<n>.zip`: `rev_out/results_audit/rv_<run>.csv` and logs,
`rv_environment.txt` (library versions and pip freeze), and the models trained here. GPU T4 x2; about 20 GPU-hours per part,
one session each (a second with resume if a part runs long).
