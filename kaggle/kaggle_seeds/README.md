# Training-seed repeats of the principal methods, on Kaggle

Seeds 1 and 2 of MDST-Net, MC-CNN-GRU, AMC-CNN and WISNet on UCI HAR and WISDM, 5 folds, conditions B, H-har-k1,
F-strat and H-gait-k1-strat, 100 episodes (evaluation_protocol.md, "Training-seed repeats of the principal methods on
UCI HAR and WISDM"). Seed 0 is the reported run.

- Scored from saved models, not retrained: MDST-Net (`models_mldsta/`, the fusion study's fullseed1 and fullseed2) and
  MC-CNN-GRU (`models_mcc/`, the method study's seeds 1 and 2).
- Trained and saved (`models_new/`): AMC-CNN (restored) and WISNet, seeds 1 and 2.

**Contents:** the matched run's evaluation code (hash-identical to `kaggle_strat/`), UCI HAR, WISDM v1.1,
`higher/` (0.2.1, Apache-2.0), the saved models, `run_kaggle_seeds.py` and `seeds_study.ipynb`.

**Output:** `/kaggle/working/seeds_kaggle_out.zip` with `results_audit/sd_<run>.csv`, logs and `models_new/`. A run is
complete at 66 `_done` rows. Settings: GPU T4 x2; the runner stops itself at 11.3 h.
