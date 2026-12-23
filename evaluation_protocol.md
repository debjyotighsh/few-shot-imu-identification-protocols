# ML-DSTA evaluation protocol (fixed before the new tests)

> Release copy: the earlier journal's name and submission ID and three local folder paths were removed. Nothing else was changed.

Written 2026-10-30, before any new baseline or new test condition has been run.

Already seen when this was written: the tier-1 baseline results, and the first UCI folds of the
strict-episode pilot. These are not blind choices with respect to those results, and the paper
should say so.

## Baselines

**Selection rule:** published few-shot or meta-learning methods that can run on windowed inertial
data. Chosen for the type of method, not for their scores.

| Method | Source | Status |
|---|---|---|
| ProtoNet | Snell et al., 2017 | pilot done |
| Matching Networks | Vinyals et al., 2016 | pilot done |
| MAML | Finn et al., 2017 | pilot done |
| MADA | Vettoruzzo et al., 2025 [7] | pilot done, 3 folds per dataset |

ProtoNet, Matching Networks and MAML share one backbone (`models.MADACNN`), so differences come
from the method.

**No result is dropped.** Every supervised baseline already run stays in the reported comparison:
MC-CNN-GRU [11], CL-GAN [20] (labelled as run, with the GAN off), CNN-LSTM [30], and the five
baselines of the manuscript, once their stored results are re-run. No method is added or removed
because of its score.

**Added 2026-10-31, before any of them was run under these conditions:** supervised encoders, to widen
the supervised group beside MC-CNN-GRU, which stays in the comparison. Rule: the standard CNN +
recurrent HAR model, a gait-identification CNN for the second task, and CNN-LSTM [30], which had only
run under the original protocol. Chosen after MC-CNN-GRU's results were seen, and the paper should
say so. They are reported whichever way they turn out.

| Method | Source | Status |
|---|---|---|
| DeepConvLSTM | Ordóñez & Roggen, 2016 | pilot done |
| IDNet (CNN only) | Gadaleta & Rossi, 2018 | pilot done |
| CNN-LSTM | Mekruksavanich & Jitpattanakul, 2021 [30] | pilot done |

All three use the shared training and the shared ridge head, so IDNet's cycle extraction, PCA and
one-class SVM are not reproduced.

## Test conditions

All conditions are scored for every method and all are reported.

| ID | Task | Episodes | Distractors or classes |
|---|---|---|---|
| A | HAR | current (random support and query) | all classes seen in training |
| B | HAR | no overlap | all classes seen in training |
| C | Gait | current | seen distractors |
| D | Gait | no overlap | seen distractors |
| E | Gait | current | unseen distractors |
| F | Gait | no overlap | unseen distractors |
| G | HAR, new activities | no overlap | 3 classes held out of training, 3-way |
| H | Fewer labels | no overlap | HAR K = 1, 3; gait K = 1, 5 with unseen distractors |

- **No overlap:** support from the first half of each chronological pool, query from the second
  half, with a one-window gap.
- **Unseen distractors:** 8 subjects kept out of all training in that fold (pilot). In the 5-fold full
  run, the other test subjects in the fold (see Stages).
- **Condition G splits**, two complementary splits by class index, so each class is held out once:
  - UCI: {Walking, Downstairs, Standing} and {Upstairs, Sitting, Laying}
  - WISDM: {Walking, Upstairs, Sitting} and {Jogging, Downstairs, Standing}

Conditions B, F, G and H (K = 1) are the four primary comparisons. A, C, D and E are reported as
context; A and C are the paper's original protocol.

## Tuning ML-DSTA

- **Allowed:** training length and episode counts, chosen from meta-epochs {10, 30} and episodes per
  epoch {50, 100}.
- **Selection data:** validation-subject scores only, under no-overlap episodes. Test-subject scores
  are never used.
- **Same effort for others:** the new few-shot baselines get the same training budget as the
  selected ML-DSTA setting. If supervised baselines look under-trained at 15 epochs, they get a
  longer budget too.
- **Disclosure:** the paper reports both the original and the tuned ML-DSTA results.
- **Limit:** pilot subjects' test scores have been seen, so the final comparison must use all subjects,
  not only the pilot folds. Written for LOSO; the full run later became 5-fold (see Stages), which also
  tests every subject.
- **Selected 2026-10-30:** 30 meta-epochs x 50 episodes (1,500 episodes), mean score 77.83, against
  77.60 for the original 10 x 50. The two are effectively tied on 2 folds per dataset; the rule picks
  the higher score. Scored on the eight subjects kept out of training, since validation sets hold
  too few subjects for 5-way gait episodes.

## Changes after the pilot began

- MADA's pilot uses 3 folds per dataset rather than 6, because of its run time.
- Early stopping: ProtoNet, Matching Networks, MAML and MADA now follow ML-DSTA's rule and cannot
  stop before half their epochs. They first ran with stopping allowed from the third epoch, which
  ended ProtoNet and Matching Networks far short of ML-DSTA's budget, so both are re-run under the
  new rule and the re-runs replace the first results. The 1,500-episode budget is a maximum.
- A WISDM check was added: ML-DSTA is also run on the baseline loader's windows (conditions A-F),
  because its own loader gives 16,707 windows, does not sort by timestamp, and the baselines' gives
  16,890.

## Pilot outcome (2026-10-31)

Results: `results_audit\strict_eval_perfold.csv`. The first ProtoNet and Matching Networks results
are kept in `results_audit\strict_eval_perfold_oldstop_protonet_matching.csv`. Direction only, no
significance claims.

- Conditions where ML-DSTA's mean is ahead, of 24 (12 per dataset), matched on subject: MC-CNN-GRU
  4, ProtoNet 14, Matching Networks 17, MAML 21, MADA 21 (3 folds).
- WISDM loader check, sorted minus ML-DSTA's own loader: A -1.51, B -3.61, C +0.81, D +6.68,
  E +0.22, F +6.05. **Decision:** the full run uses `data.py`'s windows for every method, ML-DSTA
  included, in all conditions. This needs conditions G and H added to the sorted ML-DSTA run.
- WISDM condition G rests on few folds, since not every subject has enough windows for the held-out
  classes: 5 folds for G0 and 3 for G1 (MADA 2 and 1). Subjects with two eligible classes give 2-way
  episodes, not 3-way.
- Tuning did not close the gap. Against the earlier 10 x 50 pilot, the 30 x 50 setting moved UCI
  F from 62.28 to 65.70 and WISDM B from 90.28 to 85.88.
- Few-shot baselines stopped after 800 to 1,000 meta-steps of the 1,500 maximum (ProtoNet, subject 1).

## K = 1 diagnosis (2026-10-31)

Prompted by the pilot's test-subject scores, then run on non-test subjects only: folds 3, 8, 13, 18,
23, 28, scored on the eight subjects kept out of training, minus the pilot's test subjects. Results:
`results_audit\k1_diagnosis.csv`.

- **Head:** not the cause. Other ridge penalties, centring, unit length and prototype heads stay
  within about 1 point of ridge 0.5 at K = 1 on ML-DSTA's embeddings (ridge scores best at K = 5).
- **FFT phase:** not the main cause. Zeroing it gives +1.90 (UCI) and +0.57 (WISDM) at K = 1, and
  wins 3 of 6 UCI folds.
- **Training with gait (3 folds per dataset):** the activity encoder's checkpoint and early stop use
  the mean of activity and gait validation, as in `mldsta_paper.py`. Compared with activity validation
  only, UCI K = 1 goes from 92.99 to 81.58 and K = 5 from 95.12 to 89.92. WISDM is unchanged in
  direction: K = 1 85.30 to 84.27, K = 5 91.02 to 91.91. Selection is the leading explanation but is
  not isolated, since stopping time, the SWA choice and the random stream also change.
- **Streams (activity only, 6 folds):** the temporal stream alone ties the full model on UCI (K = 1
  90.74 against 90.60, K = 5 93.38 against 93.39) and beats it on WISDM (K = 1 89.57 against 86.76,
  K = 5 94.00 against 92.11). Gait was not tested.

No change has been made to the evaluation. Selecting each encoder on its own validation score would
go beyond the tuning allowed above, so it needs the author's decision and disclosure in the paper.

## Selection test (2026-10-31)

Non-test subjects, folds 3, 8, 13 per dataset. One training run per fold, read under both rules, so
only checkpoint selection differs. Results: `results_audit\k1_diagnosis.csv` (`mldsta_sel_shared`,
`mldsta_sel_separate`), `results_audit\selection_gait.csv`, `results_audit\selection_epochs.csv`.

| Dataset | Task | Shared | Separate |
|---|---|---|---|
| UCI | HAR K = 1 | 81.58 | 93.51 |
| UCI | HAR K = 5 | 89.92 | 94.41 |
| UCI | Gait, seen distractors, no overlap | 95.90 | 95.58 |
| UCI | Gait, unseen distractors, no overlap | 74.62 | 71.15 |
| UCI | Gait, K = 1 | 55.57 | 54.02 |
| WISDM | HAR K = 1 | 86.85 | 85.37 |
| WISDM | HAR K = 5 | 92.57 | 91.62 |
| WISDM | Gait, seen distractors, no overlap | 81.15 | 86.20 |
| WISDM | Gait, unseen distractors, no overlap | 47.02 | 51.22 |
| WISDM | Gait, K = 1 | 36.78 | 39.12 |

- Shared selection causes the UCI HAR drop: the separate rule recovers it from the same training run.
- Activity validation peaks at epoch index 1 to 4 of 30 and then tends to fall, and SWA never won for
  the activity encoder, so activity meta-training adds little after pre-training.
- Episodes per fold are few and validation uses 20 episodes, so gaps of a few points may be noise.
  WISDM fold 13 at K = 1 gave 74.05 and 81.78 under the shared rule in two runs with the same seed.

## Supervised training budget (2026-10-31)

The "same effort" rule above applied: at 15 epochs with stopping allowed from the start, CNN-LSTM,
DeepConvLSTM and IDNet were under-trained on the gait task. Non-test folds 3 and 18,
`results_audit\budget_check.csv`:

- CNN-LSTM, DeepConvLSTM and IDNet mostly hit the 15-epoch cap or stopped at low validation scores
  (DeepConvLSTM on UCI stopped at 0.29 and 0.35), while MC-CNN-GRU stopped by itself at 0.98 to 1.00.
- At 50 epochs, gait with seen distractors rose by up to 15 points (DeepConvLSTM on WISDM, 71.84 to
  86.81). Gait with unseen distractors moved far less, by at most 4.4 points and on WISDM by at most
  1.7.

All supervised models therefore run at 50 epochs and cannot stop before half of them, ML-DSTA's rule.
Results: `results_audit\strict_eval_supervised50.csv`. The 15-epoch rows stay in
`results_audit\strict_eval_perfold.csv` for disclosure.

**Pilot at 50 epochs (2026-10-31).** Pilot folds, 100 episodes, direction only. ML-DSTA here is the
existing pilot result: shared selection, and on WISDM its own loader.

| Method | Conditions ahead of 24, 15 epochs | 50 epochs | Primary ahead of 12, 50 epochs |
|---|---|---|---|
| MC-CNN-GRU | 4 | 3 | 2 |
| CNN-LSTM | 18 | 14 | 6 |
| DeepConvLSTM | 18 | 18 | 9 |
| IDNet | 18 | 19 | 9 |

- Primary counts B, F, G0, G1 and H at K = 1 per dataset.
- MC-CNN-GRU's 2 primary leads are WISDM G0 and G1, which rest on 5 and 3 folds, and ML-DSTA wins only
  2 of 5 and 1 of 3 of those folds. Its third lead is UCI D, +0.63.
- Gait with seen distractors gained most from the longer budget (DeepConvLSTM +14.81 on UCI, +17.61
  on WISDM). Gait with unseen distractors moved less (at most +5.58 on UCI, none upward on WISDM).
- Longer training did not help everywhere: DeepConvLSTM on UCI G0 fell by 10.38.

## Selection rules in the full run (2026-10-31)

**Author's decision:** the full run reports ML-DSTA under both rules, with separate selection as the
main result. The paper must say this was decided after the pilot and the selection test.

- `strict_eval.py --methods mldsta` trains once per fold and writes `mldsta_shared` and
  `mldsta_separate`. Conditions G have no gait encoder, so both rules give the same G rows.
- ML-DSTA uses `data.py`'s windows on WISDM in all conditions. UCI keeps ML-DSTA's own loader: its
  values, labels and subjects match `data.py` exactly and only the channel order differs.
- Test on subject 1, whose scores were already seen, 100 episodes. `mldsta_shared` reproduces the
  pilot's HAR rows exactly (UCI A, B, H-har; WISDM A, B against `mldsta_sorted`), and gait stays within
  about 1 point (UCI D 99.38 against 99.10).
- **Condition G varies widely between runs.** With the same subject and seed, a different random
  stream moved UCI G0 from 98.44 to 88.80 and G1 from 87.22 to 96.22. Each G training now sets its own
  seed, so it no longer depends on how many episodes were scored before it. Single-fold G scores should
  not be read on their own.

## Limited training data (added 2026-10-31, fixed before it was run)

Question: does ML-DSTA hold up better than the baselines when fewer subjects are available for
training? Added after the pilot results were seen, at the author's request, and the paper should say so.
It is reported whichever way it turns out.

- **Levels:** 5 and 10 training subjects, and all of T (17 on UCI, 22 on WISDM). Five is the smallest
  number that allows 5-way gait training.
- **Who trains:** in each fold, the first n subjects of T with at least 52 dynamic windows, the target
  subjects' rule. T is already in random order per fold, so the levels nest. Every method gets the same
  subjects. Test subjects, validation subjects and unseen distractors do not change.
- **Conditions:** B, F, H-har-k1, H-gait-k1. D and G are left out because they depend on who trains or
  need extra training runs.
- **Methods:** ML-DSTA under both rules (separate is the main result), MC-CNN-GRU, CNN-LSTM,
  DeepConvLSTM, IDNet, ProtoNet, Matching Networks, MAML. MADA is left out of this pilot for run time.
- **Pilot:** the 6 pilot folds per dataset, 100 episodes. Direction only, no significance claims.
  ML-DSTA's all-subject rows are re-run under the current code. The baselines' all-subject rows are the
  existing ones in `strict_eval_supervised50.csv` and `strict_eval_perfold.csv`.
- **What supports the idea:** ML-DSTA's gap to a baseline at 5 subjects is larger than at all subjects,
  matched on subject, in most conditions on both datasets and against the strongest baseline as well as
  the others. A larger gap that still leaves ML-DSTA behind does not show ML-DSTA is better; it shows only
  that it loses less.
- **Not used as evidence:** baselines trained from scratch on the target user's few examples.
- Results: `results_audit\limited_data_5.csv`, `limited_data_10.csv`, `limited_data_all.csv`.

### Pilot outcome (finished 2026-11-01): criterion not met

All runs finished: 6 folds per method and dataset at every level, 100 episodes. Direction only.

Gap at 5 subjects minus gap at all subjects, separate rule, mean over 6 folds, in points. Positive means
ML-DSTA's gap is larger with less data.

| Dataset | Condition | MC-CNN-GRU | CNN-LSTM | DeepConvLSTM | IDNet | ProtoNet | Matching | MAML |
|---|---|---|---|---|---|---|---|---|
| UCI | B | -3.0 | +4.7 | +1.4 | +4.5 | -1.1 | -2.0 | +1.2 |
| UCI | F | -2.5 | +2.7 | -1.8 | +0.3 | +2.1 | +7.1 | +1.7 |
| UCI | H-har-k1 | -2.9 | +8.1 | +6.8 | +8.4 | +0.8 | +1.9 | +4.9 |
| UCI | H-gait-k1 | +0.8 | -3.5 | -6.1 | -3.1 | -3.2 | +2.3 | -3.4 |
| WISDM | B | +7.1 | +11.3 | +12.9 | +2.8 | -0.4 | +5.9 | -0.6 |
| WISDM | F | -7.6 | -3.2 | -2.4 | -10.3 | -2.5 | -6.6 | -3.6 |
| WISDM | H-har-k1 | +8.5 | +14.8 | +15.4 | +8.7 | +3.2 | +6.2 | -0.4 |
| WISDM | H-gait-k1 | -5.6 | -8.9 | -7.5 | -10.5 | -3.5 | -9.2 | -5.2 |

- **Against the criterion:** a majority of baselines show a larger gap in 3 of 4 conditions on UCI and 2 of
  4 on WISDM. Against MC-CNN-GRU, the strongest baseline, 1 of 4 on UCI and 2 of 4 on WISDM. The shared rule
  gives the same counts, and its H-har-k1 changes are inflated by its low all-subject score on UCI (81.48,
  separate 92.21).
- **HAR on WISDM:** the idea holds best here. From all subjects to 5, ML-DSTA loses 7.4 (B) and 5.0
  (H-har-k1), the supervised baselines 10.2 to 20.4. ProtoNet and MAML lose about as little in B, and MAML
  in H-har-k1, so this is not unique to ML-DSTA. At 5 subjects ML-DSTA is level with MC-CNN-GRU (+0.3, 2/6
  folds; +1.4, 3/6 folds).
- **Gait:** the opposite holds on WISDM and mostly for K = 1 on UCI. ML-DSTA loses 13.9 (F) and 14.2
  (H-gait-k1) on WISDM, more than every baseline. WISDM H-gait-k1 goes from the highest mean at all subjects
  (46.15) to 31.99 at 5, ahead of only DeepConvLSTM and MAML.
- **What may be claimed:** on WISDM HAR, ML-DSTA loses less than the supervised baselines when training
  subjects are few. A general claim that ML-DSTA needs less data than the baselines is not supported.
- **Decision:** not added to the full run, because the pilot does not support the general claim and it would
  add about 40 h. If the paper mentions it, this pilot is reported in full, gait included, as a pilot added
  after the main results were seen.

## Statistics

- Per-fold mean accuracy over episodes, one value per held-out subject, 95% Student-t interval.
- Two-sided Wilcoxon signed-rank, Pratt zeros, matched on subject.
- Holm correction over all ML-DSTA comparisons in the primary conditions, per dataset.
- Results are reported whichever method they favour.

## Stages

1. **Pilot:** 6 folds per dataset (every fifth subject), 100 episodes per condition. Direction and
   rough size only, with no significance claims.
2. **Full run:** all LOSO folds (66) at 600 episodes. It needs the author's go-ahead first. Estimate
   from measured training and scoring times (subject 1 and the pilot logs):

   | Methods | Per fold at 600 episodes | 66 folds |
   |---|---|---|
   | ML-DSTA, both rules | 42 min | 46 h |
   | MC-CNN-GRU, CNN-LSTM, DeepConvLSTM, IDNet | 8 min UCI, 14 min WISDM | 13 h |
   | ProtoNet, Matching Networks | 2 min | 2 h |
   | MAML | 9 min | 10 h |
   | MADA | 53 min (19 min at 100 episodes) | 58 h (21 h at 100 episodes) |

   That is about 71 hours without MADA and 129 hours with it, or 92 hours with MADA at 100 episodes.
   CL-GAN and the manuscript's five baselines are not in `strict_eval.py` and are not counted.

   **Started 2026-10-31, 15:40, on the author's go-ahead.** All methods but MADA run at 600 episodes,
   to `results_audit\strict_full.csv`. MADA then runs on all folds at 100 episodes, the first 100 of the
   same sequence, to `results_audit\strict_full_mada.csv`. The paper must disclose MADA's lower count.

   **Stopped by the author 2026-10-31, 16:05,** 25 minutes in, with no fold finished. Replaced by the
   5-fold run below.

### Full run as chosen: 5-fold subject splits (author's decision, 2026-11-01)

The author chose this over LOSO because of run time. The results were not used to design the splits. The
paper must describe this as 5-fold subject-independent evaluation, not LOSO.

- **Folds:** subjects shuffled with a fixed seed (42) and split into 5 groups: 6 per fold on UCI, 7 or 8 on
  WISDM. The partition depends on the subject ids alone. Each subject is tested once, and each fold trains
  once per method, so one trained model scores several subjects.
- **Training and validation:** the subjects outside the test group, 20% of them for validation: 20 training
  and 4 validation on UCI, 23 or 24 and 5 on WISDM. That is more than the 17 and 22 used in the pilot.
- **Unseen distractors:** the other test subjects in the same fold, none of whom train: 5 on UCI, 6 or 7 on
  WISDM, instead of 8. A smaller pool makes condition F's task less varied, so F and H-gait are not directly
  comparable with the pilot's numbers.
- **Episodes:** 200 per condition and test subject, from the same per-subject seed for every method.
- **Methods:** ML-DSTA under both rules (separate is the main result), MC-CNN-GRU, CNN-LSTM, DeepConvLSTM,
  IDNet, ProtoNet, Matching Networks, MAML. MADA is left out for run time, on the author's earlier
  instruction, so only its 3-fold pilot exists. CL-GAN and the manuscript's five baselines are not in
  `strict_eval.py`.
- **Conditions:** all, as listed above.
- **Statistics:** Wilcoxon and Holm as above, matched on test subject. Subjects in one fold share a trained
  model, so their scores are not independent and these p-values are likely optimistic; the paper must say
  so. LOSO has a milder form of this, since its folds share most training subjects. As a check, method
  differences are also reported per fold (5 values per dataset). Five values cannot reach p < 0.05 on a
  two-sided Wilcoxon, so that check is for direction and size only. A result is described as firm only when
  the subject-level test and all or nearly all folds agree.
- **Estimate:** about 18 h. Results: `results_audit\strict_folds5.csv`.

**Started 2026-11-01, 02:13, and stopped by the author soon after, with no fold finished.** Replaced by the
reply run below.

### Reply run: reduced 5-fold evaluation for an earlier submission (fixed 2026-11-02, before any of it was run)

The author set a limit of 36 hours for the whole reply, so this replaces the 5-fold design above where they
differ. New runs stop at hour 27. Anything unfinished then is reported as not tested. The paper and reply
must state every reduction below.

**Finding from the code, to be corrected in the paper.** `train_mldsta` and `mldsta_paper.py` train two
separate encoders, one per task, with separate optimizers. They share an architecture, not weights, and
the only link between them is the shared checkpoint rule. The manuscript's "same fused embeddings" and "same
fused representation" (lines 93 and 805) are wrong and must change. Under the separate rule, training each
task alone would differ from the main result only by its random stream, so HAR-only and identification-only
variants are not run. The real test of joint learning is one encoder trained on both tasks (`shared`).

**Core run:** `results_audit\reply_core.csv`, 5 folds, 100 episodes (not 200, so wider intervals). Methods:
ML-DSTA under both rules (separate is the main result), MC-CNN-GRU, CNN-LSTM, DeepConvLSTM, IDNet, Hybrid DL,
WISNet, SMO-DNN, ProtoNet, Matching Networks. Report SMO-DNN as run without the SMO refinement and Hybrid DL
as the 1D adaptation without PSO or GAN.

**Methods removed by the author, 2026-11-02, about an hour into the run:** Bi-LSTM, AMC-CNN and MAML. At that
point no reply-run score had been read for them: Bi-LSTM had finished fold 1, unread and left in the CSV to be
ignored; AMC-CNN and MAML had not started. Their pilot or original results had been seen. This overrides "no
method is removed" above, so the paper and reply must say that these baselines were removed by the authors,
and name them. Bi-LSTM and AMC-CNN appeared in the submitted Tables 6 and 7, so reviewers will notice. MAML
was the only plain MAML comparison; the meta-learning question now rests on `steps0` and `sup`.

**Bi-LSTM and AMC-CNN restored by the author, 2026-11-03, after the reply run had finished.** No
score-independent reason for removing them was found, so both are re-run with the core settings (5 folds,
100 episodes, same seeds and conditions; the F-steps conditions apply to ML-DSTA only).
Results: `results_audit\reply_restored.csv`. At this point all other reply-run results had been read, so the
paper must report the two baselines whatever they show, in the same tables and with the same tests as the
others (Holm over all primary comparisons, now 44 per dataset). The 0.3-minute Bi-LSTM fold 1 rows left in
`reply_core.csv` are not used. MAML stays removed.

### Selected ML-DSTA configuration (fixed 2026-11-03, before any of it was run)

The author asked to improve ML-DSTA after all reply-run results had been read. The candidate settings come
from the ablation on folds 1 and 2, which used test subjects, so the candidate list itself is post hoc and
the paper must say so. The selection among them uses validation subjects only.

- **Candidates:** DSTIM fusion or concatenation (`--variant full`, `concat`) x 2 or 1 sub-centres
  (`--k-sub 2`, `1`). Full with k = 2 is the reported ML-DSTA; its saved fold models are reused, not retrained.
- **Validation score:** after training, each fold's model is scored on that fold's validation subjects (the
  20% of training-pool subjects held out from training), in conditions B and F, 100 episodes, with the
  per-subject seeds and with the other validation subjects as distractors. Test subjects are not involved.
- **Rule, per fold and per encoder:** the activity encoder is the candidate with the highest validation B
  (k does not change the activity encoder, so the choice is full or concat); the identification encoder is
  the candidate with the highest validation F. Ties go to the reported setting (full, k = 2). The selected
  encoders' test scores in B, F, H-har-k1 and H-gait-k1 form "ML-DSTA (selected)".
- **Reporting:** "ML-DSTA (selected)" is reported beside, not instead of, the reported ML-DSTA, with the same
  tests against every baseline, whatever it shows. The paper states that the candidates were suggested by
  test-subject ablation results. Results: `results_audit\reply_select.csv` and `reply_select_val.csv`.
- **Check:** re-scoring the saved full, k = 2 models must reproduce the reply-run test scores exactly.
  Amended before scoring: test-time scoring draws from torch's generator, so the re-scored models can only
  match within episode noise. Outcome: mean differences of 0.00 to 0.06 points, largest per-subject 1.22.

**Outcome (2026-11-03, 18:42).** Selected: UCI HAR B 94.2, F 66.1, H-har-k1 92.7, H-gait-k1 51.4 (reported
94.1, 65.8, 93.3, 53.0); WISDM 91.4, 53.6, 84.8, 40.7 (reported 89.8, 52.6, 83.6, 38.8). Still firmly behind
AMC-CNN and MC-CNN-GRU in WISDM identification and one-shot identification. Reported in the paper as
Section IV-L and Table 11, beside the original ML-DSTA. The run paused from 08:26 to 17:48 while the laptop
slept; resumed folds skip finished ones, so no result depends on the interruption.

Conditions: A, B, C, D,
F, H-har-k1, H-gait-k1. E, G, H-har-k3 and H-gait-k5 are not run; G stays as the 6-fold pilot result. Primary
comparisons: B, F, H-har-k1, H-gait-k1. MADA and CL-GAN are not run.

**Controls, in the same run** (all with test-subject distractors; under ML-DSTA's separate rule only):

| ID | Test | Answers |
|---|---|---|
| C-static | Identification on static windows, no overlap. High scores would point to placement or orientation cues, not gait | R2.1 |
| C-walk | Enrol and query on walking, no overlap | R2.1, R2.4 |
| C-walk-other | Enrol on walking, query on other dynamic activities. Compared with C-walk | R2.1, R2.4 |
| C-gal3, C-gal6 | Gallery of 3 and 6 identities, beside F at 5 | R2.3 |
| V-eer, V-tar1 | Verification from cosine similarity to the enrolment mean, impostors from unseen subjects, no adaptation: EER and true accept rate at 1% false accepts. No ROC figure | R2.3 |
| F-noise, B-noise | Query windows with Gaussian noise of 0.2 channel standard deviations | R2.7 |
| F-drop, B-drop | Query windows with a random third of channels set to the channel mean | R2.7 |
| F-steps0, 1, 10 | ML-DSTA with 0, 1, 10 test-time inner steps, beside F at 5, same trained model | R2.6 |

Noise and dropout levels were fixed before any run and have no sweep.

**Other datasets:** 3 folds each, ML-DSTA (separate), MC-CNN-GRU, ProtoNet, conditions B, F, plus XG-within
(enrol and query in one group, walking, no overlap) and XG-cross (enrol in one group, query in another,
walking). The drop from within to cross is the result.

| Dataset | Group | Pairs | Subjects, train and validation | Limit to state |
|---|---|---|---|---|
| HHAR, phones | Phone model | All ordered pairs of 4 | 9, 4 and 2 | Gallery of at most 3, accelerometer only, resampled to 50 Hz |
| RealWorld | Body position | All ordered pairs of 7 | 15, 8 and 2 | Accelerometer only; windows do not overlap, to halve the data for run time (set before any score) |
| MotionSense | Walking trial | Trials 7 and 8 to trial 15 | 24, 13 and 3 | Separate recordings; not shown to be separate days |

None is a dedicated gait dataset, and none tests separate days. The paper must say both, and R2.2, R2.4 and
R2.7 are only partly answered as a result. ZJU-GaitAcc and OU-ISIR are not used.

**Retrained ML-DSTA variants:** first 2 of the 5 folds per dataset, compared with the core run on the same
subjects, separate rule (shared for `shared`), conditions B and F. Direction and size only. In priority
order until hour 27: `steps0` (no inner loop in training or test), `shared`, `sup` (same encoder, standard
supervised loss, nearest prototype), `k1` (one sub-centre), `concat`, `temporal`, `spectral`, `nograv` (UCI,
total-acceleration channels removed). Tables 4 and 5 keep only the rows re-run here, because no per-fold
results exist for the old ones. FiLM, cross-attention and k = 3 are not run.

## Activity-aware identification (fixed 2026-11-04, before any of it was run)

The author is preparing the paper for MDPI Sensors. The author asked for an
addition that increases novelty. The idea was chosen after reading the reply-run results, in which ML-DSTA
trails AMC-CNN and MC-CNN-GRU in WISDM identification, so its motivation is post hoc and the paper must say
so. The choice of setting uses validation subjects only.

- **Method (`act_aware_scorer`, `--act-aware`):** used only when scoring; no training changes. Each enrolment
  and query window is given the dynamic activity whose mean embedding is nearest in the activity
  encoder's space. Those means come from training subjects only, at most 300 windows per activity. A query is
  scored against each identity's enrolment windows of its own inferred activity (one normalized mean),
  falling back to the usual sub-centre score when that identity has none. The final score is
  (1 - alpha) x usual + alpha x same-activity.
- **Models:** the saved fold models of the reported ML-DSTA (full, k = 2, separate rule), UCI HAR and WISDM,
  5 folds, 100 episodes, `--fixed-score-seed`. HHAR, RealWorld and MotionSense are not run.
- **Candidates:** alpha in {0, 0.25, 0.5, 0.75, 1}, all scored on the same episodes and random draws in one
  pass. Alpha = 0 is the reported scoring. Check, done before the run on fold 1 with 2 episodes: it
  reproduced the standard path exactly on all 12 subject-condition rows.
- **Rule, per fold:** the alpha with the highest validation F (the fold's validation subjects, with the other
  validation subjects as distractors). Ties go to the smaller alpha. Its test scores in C, D, F, H-gait-k1 and
  H-gait-k5 form "ML-DSTA (activity-aware)". Activity recognition is unchanged.
- **Expected limitation, stated beforehand:** with one enrolment window per identity (H-gait-k1), the
  same-activity score equals the usual one or falls back to it, so no change is possible there.
- **Tests:** against alpha = 0 from the same run (paired: per-subject Wilcoxon, direction over 5 folds), and
  against every baseline with the same tests as the main table, on F and H-gait-k1. All five alphas' test
  scores go in a supplementary table.
- **Reporting:** reported whatever it shows, beside the reported ML-DSTA, not instead of it. If it does not
  help, the paper says that activity-aware enrolment did not improve identification.
  Results: `results_audit\act_aware.csv` and `act_aware_val.csv`.

### Outcome (2026-11-04, run 02:03 to about 06:30)

Summarized by `reply_actaware.py`, which writes `results_audit\act_aware_selected.csv` and the paper's
`sensors\table_actaware.tex`. The run followed the rule above with no changes.

- **Chosen alpha per fold:** UCI HAR 1, 0.5, 0.5, 0.25, 0.75; WISDM 1, 0.5, 0.25, 0.5, 0.75. Every fold chose
  alpha > 0.
- **Check:** alpha = 0 matches the reply run's ML-DSTA. The mean difference per condition is at most 0.11
  points, and the largest single difference for one subject is 1.3 points.
- **Against alpha = 0 (same episodes):** F +2.95 (UCI HAR) and +2.41 (WISDM), ahead in 5/5 folds on both,
  Wilcoxon p < 0.001. H-gait-k5 +2.17 and +1.14. D +0.18 and +0.20. H-gait-k1 unchanged, as stated beforehand.
- **Against baselines (Holm over 44; activity scores from the reply run):**
  - **UCI HAR:** level with MC-CNN-GRU on F (68.8 vs 68.6). New firm leads over WISNet and ProtoNet on F,
    so firm leads go from 17 to 19.
  - **WISDM:** firmly ahead of Hybrid DL, IDNet and ProtoNet on F, and level with WISNet, which was firmly
    ahead before. MC-CNN-GRU (-3.4) and AMC-CNN (-7.2) remain firmly ahead on F.
  - **Firm baseline leads on WISDM:** still 7. IDNet's lead in H-gait-k1 becomes firm only because the Holm
    set changed; its H-gait-k1 scores are identical.
- **Reported in the paper:** as Section "Activity-Aware Identification" (results) and Table `tab:actaware`,
  beside the reported ML-DSTA. Table `tab:main_rev` is unchanged.

## Fair baselines: restored components and activity-aware scoring for every method (fixed 2026-11-05)

**Status:** fixed 2026-11-05, approved by the author ("Yes, start Part A") before any new score was
computed. This runs before SGRD-390.

**Concern (pre-submission review, Major concern 5):** five baselines were simplified (AMC-CNN, SMO-DNN,
IDNet, Hybrid DL and Matching Networks), so Table `tab:main_rev` is not a ranking of the original methods.
Also, only ML-DSTA was given activity-aware scoring, which is the paper's most consistent gain.

### Part A: restore the omitted components

| Baseline | Omitted | Plan | Code |
|---|---|---|---|
| AMC-CNN | transformation, data addition and sample reconstruction | restore all three, as described in `augment.amc_*`: one transformed copy per window, and reconstruction with 2 transformed copies. Reconstruction is applied at train and test with deterministic test transforms, because the paper does not say how test samples are built. | exists in `run_baselines.py`; port it to `strict_eval.supervised_fold` |
| SMO-DNN | Spider Monkey Optimization of the hidden layer | restore: backprop first, then SMO on the hidden layer with validation loss as fitness | `run_baselines.refine_with_smo`, `smo.py`; port it |
| Hybrid DL | PSO tuning and GAN augmentation | restore both: PSO over lr, batch size and dropout, scored on validation subjects' activity accuracy, and a conditional GAN fitted on training subjects only | `pso.py`, `augment.ConditionalGAN`; port it |
| IDNet | gait-cycle extraction and one-class SVM | restore the one-class SVM: one per identity on its enrolment embeddings, with the query going to the identity with the highest decision value (and the same for verification). Cycle extraction stays omitted, because it changes the unit from windows to cycles, and every method must score the same episodes. The paper says so. | new: `sklearn.svm.OneClassSVM`, nu and gamma from the IDNet paper where stated |
| Matching Networks | full-context embeddings (FCE) | restore: a bidirectional LSTM over the support embeddings and an attention LSTM over the query, as in Vinyals et al. | new, in `fewshot.MatchingNet` |

- **Training and protocol:** everything else is unchanged: same folds, episodes, budgets, early stopping and
  test conditions.
- **Datasets (clarified 2026-11-05, as intended when fixed):** UCI HAR and WISDM, the datasets of Table
  `tab:main_rev`. HHAR, RealWorld and MotionSense ran only ML-DSTA, MC-CNN-GRU and ProtoNet, none of which
  was simplified, so nothing there needs restoring.
- **Rule for the main table, fixed now:** the restored versions are the more faithful implementations, so
  they replace the simplified rows in Table `tab:main_rev` and in its Holm family, whatever they score.
  The simplified rows move to a supplementary table beside them.
- **Where restoration fails:** if a component cannot be run (for example the GAN fails to train), the
  failure is reported and the simplified row stays, marked.

### Part B: activity-aware scoring for every method

- **Who:** every baseline trains its own activity model and identification model, so every one can use the
  rule. ML-DSTA's rule is applied to each method in its own spaces and with its own scoring head, so that
  alpha = 0 reproduces each method's own score exactly.
  - **Inferred activity:** the nearest training-subject activity mean in that method's activity embedding,
    from at most 300 windows per dynamic activity.
  - **Same-activity score:** the method's own head applied with the support windows of the query's inferred
    activity only:
    - ridge (supervised baselines): a ridge fit on those windows;
    - ProtoNet: the same-activity prototype;
    - Matching Networks: attention over those windows;
    - IDNet with the SVM: a one-class SVM on those windows.
  - **Fallback:** an identity without windows of that activity falls back to the usual score.
- **Score:** (1 - alpha) x usual + alpha x same-activity, with both terms from the same head and on the same
  scale.
- **Alpha:** chosen per fold on validation F from {0, 0.25, 0.5, 0.75, 1}, ties to the smaller, the same
  rule as for ML-DSTA.
- **Conditions:** D, F, H-gait-k5 and H-gait-k1 (no change possible at K = 1).
- **Which versions:** the restored versions of Part A, so this runs after Part A. Part A saves every
  fold's activity and identification models, so Part B only rescores them and trains nothing.

**Tests:**
- **Rule versus no rule:** each method's chosen alpha against its own alpha = 0, paired as for ML-DSTA.
- **ML-DSTA versus baselines, both with the rule:** activity-aware ML-DSTA against every activity-aware
  baseline, Holm over 44 per dataset, as in the main table.

**Reporting, fixed now:**
- **Paper:** a table of every method with and without the rule.
- **If baselines gain as much as ML-DSTA:** the rule is presented as a method-independent contribution, and
  ML-DSTA's standing is judged with every method using it.
- **If they gain less:** that is reported with its tests, not as proof that ML-DSTA is better.

### Part C: wording, needs no run

- **Retitle:** Section "Comparison with Baselines" becomes "Comparison with Re-implemented Baselines". It
  states that the ranking is of these re-implementations under a shared protocol, not of the original
  published systems.
- **Deviations table:** a table in Section "Baselines" listing every remaining deviation for each method:
  - the original component;
  - what was done here;
  - whether it was restored.

**Results:** `results_audit\restored_full.csv`, `actaware_all.csv`, `actaware_all_val.csv` and logs.

**Run order:**
1. Implement Part A and smoke-test it on one fold with 2 episodes; check code and timing only.
2. Run Part A, 5 folds.
3. Implement Part B and smoke-test it, including the check that alpha = 0 equals each method's own score.
4. Run Part B.
5. Make the tables, then the text.

### Part A outcome (run 2026-11-05 20:17 to 2026-11-06 02:16, one attempt, 330 of 330 subjects)

Complete: 5,685 rows, no NaN, 50 fold models (5 methods x 2 datasets x 5 folds) in `results_audit\baselines`.
Per-condition differences are in `results_audit\partA_simplified_vs_restored.csv`; the recomputed Holm
families (restored rows replacing the simplified ones, ML-DSTA without the activity-aware rule) are in
`partA_holm_UCI.csv` and `partA_holm_WISDM.csv`.

- **Restored minus simplified, F (identification, 5-way 15-shot):**
  - UCI HAR: Hybrid DL +5.8, Matching +4.1, IDNet +4.9, AMC-CNN -2.2, SMO-DNN +0.1.
  - WISDM: Matching +2.3, Hybrid DL -0.9, IDNet -3.8, AMC-CNN -2.4, SMO-DNN +0.0.
  - SMO-DNN barely changes anywhere (all |delta| < 0.2). IDNet's activity scores are unchanged by design,
    since only its identification moved to the one-class SVM.
- **Main-table Holm family (44 per dataset), firm wins / firm losses for ML-DSTA:**
  - UCI HAR: 17 / 0 before, 16 / 0 after. Lost: the F win over Matching. No new losses.
  - WISDM: 0 / 7 before, 2 / 10 after. New wins: F over Hybrid DL and IDNet. New losses: AMC-CNN on
    H-har-k1, IDNet and Matching on H-gait-k1.
  - Together: 17 / 7 before, 18 / 10 after.
- **Per the rule fixed above,** these restored rows replace the simplified ones in `tab:main_rev`. The paper
  is not yet updated: Part B changes the same table.

### Part B implementation (2026-11-06, before any Part B score was looked at beyond the check below)

- **Code:** `strict_eval.act_aware_baseline` with `--act-aware` and `--load-baselines`; analysis in
  `reply_actaware_all.py`; runner `run_actaware.ps1`.
- **Same-activity scores:** the method's own head on the support windows of the query's inferred activity,
  with the labels present there. That is: ridge for the supervised baselines; one-class SVMs for IDNet;
  `_logits` for ProtoNet and for Matching Networks with full-context embeddings.
- **Deviation from "trains nothing":** only the five restored baselines had saved models. MC-CNN-GRU,
  WISNet, Bi-LSTM, CNN-LSTM, DeepConvLSTM and ProtoNet ran before models were saved, so Part B trains them
  again with the same code and seeds and saves them.
- **Check (UCI HAR fold 1, 100 episodes):** alpha = 0 equals each method's own score exactly, on D, F and
  H-gait-k1 for all seven methods checked. That includes the retrained MC-CNN-GRU and ProtoNet, so retraining
  reproduces the main run. Timing: 0.1 to 0.7 min per reused model and 1.1 and 0.7 min per retrained one.

### Part B outcome (run 2026-11-06 05:44 to 07:17, one attempt; fold 1 of UCI HAR rescored)

- **Bookkeeping fix:** at the start of the full run, `strict_eval.finished` dropped the check run's fold-1 rows.
  They are named `<name>_aaNNN`, so they did not match their `_done` row `<name>`, but the fold was still
  skipped. The fix strips the suffix. Fold 1 was rescored from the saved models; the scores are identical,
  since alpha = 0 and retraining are exact. The file before the fix is `actaware_all_before_fold1.csv`.
- **Complete:** 726 of 726 subjects, 14,520 rows, no NaN. alpha = 0 equals each method's own score exactly,
  for all 11 baselines, both datasets, and D, F and H-gait-k1.
- **Outputs:** `reply_actaware_all.py` writes `actaware_all_selected.csv` and `actaware_all_holm.csv`; the
  printout is in `actaware_all_report.txt`.
- **Gain on F, chosen alpha minus alpha = 0 (UCI HAR / WISDM):**
  - ML-DSTA +2.9 / +2.4;
  - ProtoNet +2.5 / +3.8; IDNet -0.5 / +4.6; MC-CNN-GRU +1.8 / +0.5; Bi-LSTM +1.7 / +0.9;
  - WISNet +1.3 / +0.3; Hybrid DL +0.7 / +0.3;
  - Matching -0.2 / 0.0 (WISDM: alpha = 0 chosen in every fold); CNN-LSTM -0.7 / 0.0;
  - SMO-DNN -0.7 / -0.1; AMC-CNN -1.4 / -0.6; DeepConvLSTM -1.4 / -0.5.
  - **Reading, by the reporting rule fixed above:** several baselines gain as much as ML-DSTA on at least
    one dataset (ProtoNet and IDNet on WISDM, MC-CNN-GRU on H-gait-k5 of UCI HAR, +3.4 against +2.2). So the
    rule is a method-independent contribution, and ML-DSTA's standing is judged with every method using it.
- **ML-DSTA against every baseline, both with the rule (Holm over 44 per dataset), firm wins / losses:**
  - UCI HAR: 18 / 0.
  - WISDM: 4 / 10. Wins: F over Hybrid DL, DeepConvLSTM, IDNet and SMO-DNN. Losses:
    - AMC-CNN on B, F, H-har-k1 and H-gait-k1;
    - MC-CNN-GRU on F, H-har-k1 and H-gait-k1;
    - IDNet, ProtoNet and Matching on H-gait-k1.
  - Together: 22 / 10.
  - For comparison: 22 / 7 with the rule for ML-DSTA only and the simplified baselines (the current paper),
    and 18 / 10 with the rule for no one and the restored baselines (Part A).
- **Highest mean F with the rule:**
  - UCI HAR: MC-CNN-GRU 70.4, ML-DSTA 68.8, WISNet 64.1 (MC-CNN-GRU against ML-DSTA is not firm).
  - WISDM: AMC-CNN 59.2, MC-CNN-GRU 58.9, Matching 55.6, WISNet 55.4, ML-DSTA 55.1.

### Paper updated (2026-11-06)

- **Tables:** every table with baseline rows now uses the restored versions: `tab:main_rev` (Holm recomputed),
  protocol, controls, robustness and selected configuration. The simplified rows are in Appendix A
  (`table_simplified.tex`, `tab:main_simplified`).
- **New table `tab:actaware_all`:** every method with and without the rule (`table_actaware_all.tex`). The
  baseline rows were removed from `tab:actaware`.
- **Part C:** the comparison is retitled "Comparison with Re-implemented Baselines", with a statement that it
  ranks re-implementations, and the deviations table `tab:deviations` is added in Section "Baselines".
- **Text:** rewritten in the Baselines section, the main results, the activity-aware results, Discussion,
  Statistics, Limitations, Conclusion, abstract, Introduction and cover letter. The counts are 18 / 10, and
  22 / 10 with the rule for every method; the F range under the strict protocol is 46.1 to 68.6.
- **Figures:** `fig_protocol` and `fig_spread_rev` regenerated.

## SGRD-390 gait identification (fixed 2026-11-06, before any SGRD-390 score was computed)

**Status:** fixed 2026-11-06 with the author's approval ("OK"), after a revision for Parts A and B and a
recount of the data. Seen before fixing: only the data's format and window counts, no model output. The
evaluation stays at 5 subject folds (the author's decision, 2026-11-06; LOSO was estimated at 60 to 70 h for
UCI HAR and WISDM alone).

**Why this dataset:** SGRD-390 (Abdulrahman, Sabir & Maghdid, Frontiers in Computer Science, 2026,
doi:10.3389/fcomp.2026.1752141; data doi:10.6084/m9.figshare.30597743, CC BY 4.0) has 390 people, each
with 10 separate walks holding a Samsung Galaxy A53. It tests what the five current datasets cannot:
- identification against large galleries;
- a large unseen population;
- enrolment and queries drawn from separate walks, with the phone held freely in the hand.

**What it cannot test:**
- **Activity recognition:** walking only, so there is no HAR, and no method gets the activity-aware rule
  (Part B). Every method is scored with its own head, as in Table `tab:main_rev`.
- **Days:** it gives no recording dates, so this is not a test across days.

**The author's aim, and the rule that applies to it:** the author wants to show ML-DSTA is better than the
baselines. The test is designed to answer that question, not to produce that answer. Everything below is
fixed before any score is seen. The result is reported whichever way it goes, and the paper's claims follow
the result.

**Data:**
- **Files:** `data/SGRD-390/Dataset.zip`, `<root>/All_Sensor_390/<code>/*.csv`: 390 participant
  folders of exactly 10 trial files each (recounted 2026-11-06).
- **Skipped:**
  - the `.~lock` files;
  - the archive's other top-level directory, which holds extracted-feature and summary CSVs (10 files,
    195 to 329 columns), not raw signals.
- **Privacy:** file names contain first names. The loader keys participants by folder code, then by an
  integer. No name is printed, stored in results or used in the paper.
- **Trial order:** the trial number is the digits at the end of the file name's first `_`-separated part,
  or the second part when it is all digits. Trials are ranked 1 to 10 by that number, and the rank is
  taken as the recording order; the data give no timestamps.
- **Files without a number:** 13 files (the draft's count of 5 was a parsing error), 9 of them from one
  participant whose files follow a different naming scheme. They are kept and ranked after the numbered
  files, in file-name order. The split below needs only separate walks, not their true order, so this does
  not affect the absence of overlap.
- **Columns:** the nine sensor columns are taken by name. One file has an extra tenth column, which is
  ignored.
- **Trial length:** 189 to 967 samples (median 327), so every trial gives at least two windows.
- **Channels:** accelerometer and gyroscope, 3 axes each, 6 channels.
- **Magnetometer:** not used. Collection took place at two indoor locations, and heading and building
  would let a model identify where and in which direction someone walked rather than who they are.
- **Windows:** 128 samples at the native 30 Hz (4.3 s), step 32, within each trial only.
  - **No resampling:** the files have no timestamps.
  - **Step 32, not 64:** with step 64 only 5 of 390 people reach the 52 windows the other datasets
    require; with step 32, 350 do.
- **Normalization:** per-fold channel standardization from training subjects, as for every dataset.

**No overlap between enrolment and queries:**
- **Split by trial:** with step 32, neighbouring windows share 96 samples, so the chronological half
  split with a one-window gap would overlap. Every SGRD condition therefore takes enrolment windows from
  trial ranks 1 to 5 and queries from ranks 6 to 10.
- **Groups:** these are groups 0 and 1, and the existing `cross_episode` and XG-cross code applies.
- **Eligibility:** an identity needs at least 15 windows in ranks 1 to 5 and at least 10 in ranks 6 to 10.
  All 390 participants qualify: the median is 34 windows per half, the minimum 19 in ranks 1 to 5. In
  total there are about 27,000 windows.

**Folds and subjects:**
- **Folds:** 5 subject folds (`subject_folds`, seed as for the other datasets), about 78 test subjects each.
- **Validation and training:** validation subjects drawn as in the main run; the rest train.
- **Distractors:** the other test subjects of the fold, never seen in training.

**Conditions:** all are scored for every method, and all are reported.

| ID | What | Gallery | Enrolment K | Queries |
|---|---|---|---|---|
| S-5 | enrol on ranks 1-5, query ranks 6-10 | 5-way | 15 | 10 |
| S-5-k1 | as S-5 | 5-way | 1 | 10 |
| S-20 | as S-5 | 20-way | 15 | 10 |
| S-50 | as S-5 | 50-way | 15 | 10 |
| S-conv | conventional: random split, any trial, distractors seen in training | 5-way | 15 | 10 |
| S-eer | verification, enrolment mean from ranks 1-5, genuine and impostor queries from ranks 6-10 | all other test subjects as impostors | 15 | all |

- **Primary:** S-5, S-5-k1 and S-50.
- **Secondary:** S-20, S-conv and S-eer. S-conv replicates the protocol effect on a large dataset.
- **Episodes and seeds:** 100 per test subject and condition, with per-subject seeds as elsewhere.
- **Gallery-size limit:** a method that cannot score a gallery is reported as not run, with the reason.

**Methods, fixed now and not chosen by result:**
- **The set:** ML-DSTA plus the eleven baselines of Table `tab:main_rev`: MC-CNN-GRU, WISNet, Hybrid DL,
  Bi-LSTM, AMC-CNN, CNN-LSTM, DeepConvLSTM, IDNet, SMO-DNN, ProtoNet and Matching Networks.
- **Excluded:** MADA and MAML, as in the main run.
- **ML-DSTA:** the reported configuration (full DSTIM, k = 2, the identification encoder of the separate
  rule), with the same hyperparameters and no tuning on SGRD. There are no activity labels, so only the
  identification encoder is trained.
- **Baselines:** their main-run settings and training budget. They train only their identification model,
  because a one-class activity model cannot be trained.
- **Restored versions:** AMC-CNN, SMO-DNN, Hybrid DL, IDNet and Matching Networks are run in their restored
  versions from "Fair baselines", Part A, which replace the simplified ones in the main comparison.
  - **AMC-CNN and Hybrid DL:** their augmentation and GAN are fitted to identity labels, and Hybrid DL's
    PSO is scored on validation identification accuracy.
  - **IDNet:** keeps the one-class SVM, for identification and verification.
  - **Matching Networks:** with full-context embeddings.
  - **Remaining deviations:** those of Table `tab:deviations`, unchanged.
- **Code change needed:** a gait-only path in `supervised_fold`, `episodic_fold` and `mldsta_fold`.

**Statistics:** as in the main comparison.
- **Pairing:** test subject and seed.
- **Tests:** Wilcoxon (Pratt), Holm-corrected over the 33 primary comparisons (3 conditions × 11
  baselines).
- **"Firm":** Holm p < 0.05 and at least 4 of 5 folds in the same direction.
- **Secondary conditions:** uncorrected, and not called firm.

**Reporting:**
- **Paper:** a results subsection and a table with every method and condition, a column in Table
  `tab:dataset_comparison`, and the dataset paper and data DOI cited.
- **Text:** follows the result. If ML-DSTA is ahead, the claim is limited to this dataset and these
  conditions. If it is level or behind, the paper says so as plainly as it says the WISDM result.
- **Not claimed:** cross-day stability.

**Run order:**
1. Implement the loader and the gait-only paths.
2. Smoke run: one fold, 2 episodes. This checks the code, times the run and confirms that no names appear
   in output. Its accuracies are not read beyond a check that they are not NaN.
3. Full run in the background with the laptop held awake, after the author's go-ahead and with the measured
   time estimate.

- **Results:** `results_audit\sgrd.csv` and `sgrd.log`.

### Smoke run (2026-11-06, 08:04 to 09:11): passed

- **Run:** fold 1, 2 episodes, all 12 methods.
- **Checks:** 936 of 936 subjects done, no NaN, no traceback. The log's vocabulary is technical terms and
  participant numbers only, so no names appear.
- **Coverage:** S-conv covers 73 of 78 subjects; five have fewer than the 52 windows it needs.
- **Exit code:** 9, after every write, like the shutdown crash of earlier runs.
- **Disclosure:** while parsing timings, three score lines of one ML-DSTA test subject (2 episodes) were
  printed by mistake. No other smoke accuracy was looked at, and nothing in this plan was changed after it.
- **Timing per fold:**
  - training all methods: 56 min;
  - scoring ML-DSTA at 100 episodes: about 7.5 h, mostly the inner loop at S-20 and S-50;
  - scoring the baselines: about 1 h.
  - The full run is therefore about 45 to 50 h.
- **Full run:** started 2026-11-06 09:13 on the author's standing instruction to start it after a
  successful smoke run.

### Folds in parallel (2026-11-06 15:54, author's decision; no SGRD-390 score looked at)

- **Why:** at 15:10 the run was GPU-latency bound (GPU about 36% busy, CPU about 18%), with ML-DSTA's
  fold-1 scoring 61 of 78 subjects through. Only row counts were read.
- **Change:** `strict_eval.py --folds` runs only the listed folds. A second process, `run_sgrd_b.ps1`,
  scores folds 4 and 5 into `results_audit\sgrd_b.csv`. A watcher stops `run_sgrd.ps1` once
  `sgrd.csv` holds the 2,808 `_done` rows of folds 1 to 3.
- **No effect on scores:** each fold is seeded from its own test subjects, and every method reseeds at the
  start of a fold, so a fold draws the same training and episodes in either process. Nothing else in the
  plan changes.
- **Merge:** rows with a `_done` row, from `sgrd.csv` for folds 1 to 3 and from `sgrd_b.csv` for folds 4 and
  5; 4,680 subjects in all. (Superseded by the next section.)
- **Outcome at 17:13:** the gain was smaller than estimated: about 1.25 times the single-process throughput,
  with the GPU then about 96% busy.

### Folds on Kaggle (2026-11-06, author's decision; no SGRD-390 score looked at)

- **Split:**
  - laptop run 1 (`run_sgrd.ps1`): folds 1 and 2, stopped by a watcher at 1,872 `_done` rows;
  - laptop run 2 (`run_sgrd_b.ps1`): fold 4, stopped at 936;
  - Kaggle, GPU T4 x2: folds 3 and 5, one per GPU (`kaggle_sgrd/run_kaggle.py`), into `sgrd_k3.csv` and
    `sgrd_k5.csv`.
- **Same command:** the same `strict_eval.py` command, plus `--folds` and `--pretrain-batch 128`. The second
  keeps ML-DSTA's pre-training batch at the laptop's value, which `configure_backend` would raise to 256 on a
  16 GB card. No other setting depends on the GPU.
- **Hardware and software:** the T4 is the same architecture as the laptop's GTX 1650 (Turing, compute 7.5;
  no TF32). PyTorch and library versions are Kaggle's and are recorded in the Kaggle log; the laptop runs
  torch 2.11.0+cu128, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2. Floating-point results, and so training,
  can differ slightly. This is not a bias, and the paper states which folds ran where.
- **Data sent:** only `cache_sgrd.npz` (windowed signals, participants as integers 1 to 390, checked to hold no
  names) and the code, to a private Kaggle dataset uploaded by the author. The raw zip, whose file names hold
  first names, is not uploaded.
- **Bundle check (laptop):**
  - the vendored `higher` is the one imported;
  - the data loads with 390 subjects in five folds of 78;
  - the runner starts a fold, stops it at its time limit and zips the output.
  - The check trained for about 2 minutes on the laptop GPU and wrote no score.
- **Merge:** rows with a `_done` row, from `sgrd.csv` (folds 1 and 2), `sgrd_b.csv` (fold 4), `sgrd_k3.csv` and
  `sgrd_k5.csv`; 4,680 subjects in all. If Kaggle cannot run, folds 3 and 5 run on the laptop instead.
- **Kaggle session 1:** started 2026-11-06, about 17:00. At 4.5 h both folds were still in ML-DSTA, with 0 of
  936 `_done` rows; only these counts were seen.
- **Kaggle session 1 outcome (checked 2026-11-07, counts only):** both folds finished within the session, so no
  resume was needed.
  - `sgrd_k3.csv` and `sgrd_k5.csv`: 936 `_done` rows each, 78 for each of the 12 methods.
  - The subjects are exactly folds 3 and 5 (seeds 377042, 366042), with no overlap with each other or the
    laptop files.
  - No NaN and no duplicate (subject, method, condition) rows. Subjects are integers.
  - Per method there are 78 subjects in each condition, except S-conv with 70 per fold. The S-conv rule skips
    subjects with too little data.
  - Times per fold: ML-DSTA 314 min; baselines 9 to 25 min each.
  - Logs: Tesla T4, 14.6 GB, compute 7.5. Kaggle's torch version was not printed, so it is not recorded.
    The only warnings are two SyntaxWarnings from the vendored `higher`.
  - Output is kept unchanged in `results_audit/kaggle_s1/`. Its saved model files are kept but not loaded.

### Resuming within a fold (2026-11-06 22:xx, author's decision; no SGRD-390 score looked at)

- **Why:** a fold's rows were kept only once the method had finished the fold. If ML-DSTA needs more than
  Kaggle's 11.3 h session on a T4, each new session would score it from the start.
- **Change:** `strict_eval.py --resume-partial`.
  - Rows of an unfinished fold are kept, except a last line cut off mid-write.
  - The fold's saved ML-DSTA model is loaded, and baselines load theirs from `--load-baselines`.
  - Only the missing (subject, condition) pairs are scored.
  - It is used for the Kaggle folds from session 2 on, in bundle version 2.
- **Effect:**
  - Episodes are seeded per subject and condition, so a resumed condition draws the same episodes.
  - For the baselines the resumed scores are identical. The check below confirms this.
  - ML-DSTA's test-time query augmentation draws from torch's generator. After a resume, that stream starts
    from the fold seed again rather than continuing, so a resumed ML-DSTA condition is a fresh random draw of
    the augmentation, not a selection.
  - The laptop folds ran without the flag until the pause of 2026-11-07 (next section), and resume with it.
- **Check (laptop, CPU, scratch copy):**
  - CNN-LSTM with 1 epoch, 2 episodes, fold 3, S-5, S-5-k1 and S-eer, scored in full.
  - Then a partial file was made: 101 rows plus a row cut in half, with no `_done`.
  - The resumed run loaded the saved model, kept the 101 rows and scored the other 211.
  - The result matched the uninterrupted run in every row: 312 rows, no duplicates, identical values.
  - ML-DSTA's loading path was checked with the laptop's saved fold-1 model at 1 episode: it loaded rather
    than trained.
  - No score was printed or read, and the test files were deleted.

### Pause on the laptop (2026-11-07 04:33, author's decision; no SGRD-390 score looked at)

- **What:** both laptop processes were stopped by hand at 04:33 on the author's request, to be resumed later.
  - The watchers and runners were stopped first, then the two `strict_eval.py` processes, so nothing restarted.
  - The Kaggle session (folds 3 and 5) was not touched.
- **State at the pause (row counts only):**
  - `sgrd.csv`: fold 1 complete (936 `_done`). Fold 2: ML-DSTA model trained and saved
    (`SGRD-390_mldsta_389042.pt`), 154 ML-DSTA rows over 32 test subjects; no baseline started.
  - `sgrd_b.csv`: fold 4: ML-DSTA model saved (`SGRD-390_mldsta_352042.pt`), 313 ML-DSTA rows over 65 test
    subjects; no baseline started.
  - Both files end with a complete line.
- **Resume:** `run_sgrd_resume.ps1 -Part a` (folds 1-2, `sgrd.csv`) and `-Part b` (fold 4, `sgrd_b.csv`). They use
  the same command as before plus `--folds` and `--resume-partial` (previous section). The saved fold model is
  loaded, not retrained, and only the missing (subject, condition) pairs are scored.
- **Effect:** as in the previous section. The remaining ML-DSTA conditions of folds 2 and 4 draw the
  test-time augmentation afresh from the fold seed. Episodes, models and every baseline are unchanged.
- Not used: folds 2 and 4 moved to Kaggle instead (next section).

### Folds 2 and 4 moved to Kaggle (2026-11-07, author's decision; no SGRD-390 score looked at)

- **Why:** Kaggle finished folds 3 and 5 in about 8.5 h each, against roughly 10 to 12 h for the laptop to
  finish folds 2 and 4. Running them there also keeps each fold on a single machine.
- **What:** Kaggle session 2, GPU T4 x2, folds 2 and 4 from the start, one per GPU, into `sgrd_k2.csv` and
  `sgrd_k4.csv`. The command is the same as for session 1.
- **Laptop rows set aside:** the laptop's unfinished rows of folds 2 and 4 are not used. That is 154 ML-DSTA rows
  of fold 2 in `sgrd.csv` and 313 of fold 4 in `sgrd_b.csv`. They have no `_done` row, so the merge rule drops
  them anyway. None of their values was read. The files are kept unchanged.
- **Bundle version 3:** the evaluation modules and cache are byte-identical to the laptop's current files
  (hash-checked), so version 3 includes the `--resume-partial` code of version 2. The changes from version 2:
  - `run_kaggle.py` writes the torch, CUDA, numpy, scipy, scikit-learn and Python versions at the top of each
    fold log;
  - the notebook `sgrd_folds_2_4.ipynb` passes `--folds 2,4`.
- **Check (laptop, scratch copy, about 2 min on the then idle laptop GPU):** the runner started fold 2, wrote
  the versions into the log, stopped at its time limit and zipped the output. No score was written, and the copy
  was deleted.
- **Merge, updated:** fold 1 from `sgrd.csv`, folds 2 to 5 from `sgrd_k2.csv` to `sgrd_k5.csv`, `_done`-backed
  rows only; 4,680 subjects in all.
- **Kaggle session 2:** started 2026-11-07 05:38 UTC (11:08 IST) on 2 x Tesla T4, driver 580.178.04.
  - Versions: torch 2.11.0+cu130 (CUDA 13.0), numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, Python 3.13.
    Session 1 most likely ran the same image, but its versions were not printed.
  - At 6.5 h: fold 2 had 468 of 936 `_done` rows, fold 4 546. ML-DSTA finished between 5.0 and 5.5 h, as in
    session 1. Only these counts were seen.

### Analysis script (written 2026-11-07, before any SGRD-390 score was read)

- **Script:** `sgrd_analysis.py` implements "Statistics" and "Reporting" above, with no choice left open.
- **Merge:**
  - fold 1 comes from `sgrd.csv`; folds 2 and 4 from `results_audit\kaggle_s2\`; folds 3 and 5 from
    `results_audit\kaggle_s1\`;
  - only `_done`-backed rows of the file's own fold are kept;
  - it refuses to compute anything unless every fold has all 12 methods for exactly its 78 planned subjects,
    with no NaN and no duplicates.
- **Per condition:**
  - the mean and 95% t interval over test subjects;
  - ML-DSTA minus each baseline, per subject, signed so that positive favours ML-DSTA (a lower EER for S-eer);
  - the number of folds favouring each side;
  - a two-sided Wilcoxon (Pratt) test.
- **Holm and firm:** Holm is applied over the 33 primary comparisons. "Firm" means Holm p < 0.05 and at least
  4 of 5 folds in the same direction. Secondary conditions are uncorrected and never marked firm.
- **Outputs:** `sgrd_all.csv`, `sgrd_means.csv` and `sgrd_comparisons.csv`. With `--tex`, it also writes the
  table `tab:sgrd`.
- **Test, made-up data only:** planted effects were recovered as planted.
  - ML-DSTA firmly ahead of one baseline, and one baseline firmly ahead of ML-DSTA.
  - The EER sign was correct.
  - The null baselines were not firm.
  - The Holm values matched statsmodels.
  - A fold missing one `_done` row was refused, and a stray unfinished row was dropped.
  - The made-up files were deleted afterwards.
- **Check on the real files (`--check`, counts only):**
  - folds 1, 3 and 5 pass, each with 936 `_done` rows;
  - folds 2 and 4 are awaited;
  - the laptop's unfinished fold-2 rows are dropped.

### Outcome (2026-11-07; Kaggle session 2 ended 13:20 IST; analysis run once, as fixed)

- **Data:**
  - Session 2 finished both folds in about 7.7 h. ML-DSTA took 305 and 304 min; the baselines took 9 to
    22 min each. There was no error.
  - The merge check passed for all five folds: 936 `_done` rows each, 390 subjects and 27,612 result rows,
    with no NaN and no duplicates.
  - The session 2 output is kept unchanged in `results_audit/kaggle_s2/`.
- **Primary:** 29 of 33 comparisons are firm in ML-DSTA's favour and 4 are firm in the baseline's favour. All
  33 are firm one way or the other.
  - **S-5:** ML-DSTA is ahead of all 11 baselines, at 97.2%. The narrowest margins are AMC-CNN (+1.1 points)
    and MC-CNN-GRU (+1.4), each with 4 of 5 folds.
  - **S-5-k1 and S-50:** ML-DSTA is ahead of 9 baselines. **MC-CNN-GRU and AMC-CNN are firmly ahead of
    ML-DSTA:**
    - S-5-k1: ML-DSTA 89.5% against MC-CNN-GRU 95.0% and AMC-CNN 92.1%;
    - S-50: ML-DSTA 85.7% against MC-CNN-GRU 95.0% and AMC-CNN 91.1%.
- **Secondary (uncorrected, not called firm):**
  - **S-20:** the same pattern. MC-CNN-GRU and AMC-CNN are ahead, by 5.4 and 2.8 points; ML-DSTA is ahead of
    the other 9.
  - **S-conv:** every method is between 92.8% and 99.9%. ML-DSTA's 99.1% is behind five baselines by less
    than 1 point each. This is the protocol effect again: the conventional split makes the task easy.
  - **S-eer:**
    - MC-CNN-GRU (1.5%) and AMC-CNN (2.4%) have a lower EER than ML-DSTA (4.7%);
    - WISNet and Bi-LSTM are level;
    - ML-DSTA is better than the other 7.
- **Reading, for the paper:**
  - On SGRD-390, ML-DSTA is best at 5-way 15-shot identification.
  - It is not best overall. Its accuracy falls with one enrolment window and with larger galleries, while
    MC-CNN-GRU stays at about 95% from 5 to 50 identities. MC-CNN-GRU and AMC-CNN are firmly better at
    one-shot and 50-way identification, and have the lower EER.
  - The paper states this as plainly as the WISDM result.
- **Note on the p values:** they are small because there are 390 paired subjects. Subjects in one fold share
  the trained models, so the pairs are not fully independent. The fold criterion (at least 4 of 5) guards
  against this.
- **Files:**
  - `results_audit/sgrd_all.csv`, `sgrd_means.csv` and `sgrd_comparisons.csv`;
  - the table is in `sensors\table_sgrd.tex`, regenerated in MDPI layout from the same run with no change to any
    value.
- **Paper updated (2026-11-07, author's go-ahead):** `sensors.tex` now covers SGRD-390.
  - New Section `sec:sgrd`, with Table `tab:sgrd`.
  - A SGRD-390 column in `tab:dataset_comparison` (26,721 windows), a dataset paragraph and the step size in
    `tab:hyperparams`.
  - The Kaggle hardware and versions, and the fold and Holm counts in the testing procedure.
  - One sentence each in the abstract, introduction, contributions, discussion, significance section and
    conclusion. Each states that MC-CNN-GRU and AMC-CNN are ahead with $K = 1$ and with 20 or 50 identities.
  - Limitations: days, gallery size, the two machines, and post-hoc order.
  - The dataset reference, the CC BY 4.0 data DOI, and the ethics statement.
  - The paper compiles at 34 pages, with no undefined references.

## Walking controls on common subjects (2026-11-07, author's decision)

- **Why:** in Table `tab:controls_rev`, "Walk" (21 UCI HAR, 36 WISDM test subjects) and "Walk to other" (30 and 35)
  were averaged over different subjects, so the two columns could not be compared. Several methods scored
  higher on stair walking than on walking itself.
- **Rule (fixed before the new values were computed):** both columns are averaged over the same subjects.
  - These are the subjects that have both conditions for every method: 21 on UCI HAR, 35 on WISDM.
  - The rule is implemented in `reply_tables.common_rows`. No new run was made; existing per-subject rows were
    reused.
- **Check:** the regenerated table differs from the published one only in these two columns (25 cells).
  Every other column was reproduced exactly.
- **Result:**
  - The pattern remains, so it is not an artefact of the subject mix.
  - On UCI HAR, 8 of 12 methods score higher on stair walking than on walking, by up to 19.7 points
    (Matching Networks).
  - ML-DSTA: Walk 73.3%, Walk to other 67.0% (69.0% on the 30-subject set).
  - WISDM: Walk on 35 subjects, 83.8% for ML-DSTA.
- **Design difference, now stated in the paper:**
  - In "Walk", enrolment uses the first half of the walking windows and queries the second half
    (`gait_episode`, chrono).
  - In "Walk to other", enrolment is drawn from all walking windows (`cross_episode`).
  - Its effect was not tested. The paper now claims transfer to stair walking, not better recognition there.

## Sensitivity analyses of the primary comparisons (fixed 2026-11-07, before any of them was computed)

- **Why:**
  - Subjects in one fold share a trained model, so the subject-level Wilcoxon p values are likely optimistic,
    as the paper states.
  - Several claims are "level" or "within 1.4 points", and these rest only on non-significance.
- **Status:** the author's decision ("Yes, add all three"). The primary rule (Wilcoxon-Pratt, Holm, at least
  4 of 5 folds) is unchanged.
  - These analyses are secondary. They are reported in full whatever they show, and where they disagree with
    the primary rule the paper says so.
  - Nothing below was computed before this section was written.
- **Comparisons:** the same primary families as the main analysis.
  - UCI HAR and WISDM: 44 each (B, F, H-har-k1 and H-gait-k1 against 11 baselines, restored versions, as in
    Table `tab:main_rev`).
  - SGRD-390: 33 (S-5, S-5-k1 and S-50).
  - The unit is the per-subject difference, ML-DSTA minus the baseline, in points; it is signed so that
    positive favours ML-DSTA. The folds are those of the main analysis.
- **1. Mixed-effects model:**
  - For each comparison, a random-intercept model of the per-subject difference with fold as the group
    (statsmodels MixedLM, REML): $d_{ij} = \mu + u_j + e_{ij}$.
  - Its estimate of $\mu$ and its standard error give a p value and a 95% interval from a t distribution with
    folds - 1 = 4 degrees of freedom. This is because the information on $\mu$ comes from five folds.
  - The p values are Holm-corrected within each family (44, 44, 33).
  - A comparison counts as significant when the Holm p < 0.05.
- **2. Bayesian correlated t-test** (Corani and Benavoli 2015, the single-dataset form used in Benavoli et al.,
  JMLR 2017):
  - It is computed on the five fold means of the per-subject difference, with correlation rho = 1/5.
  - The posterior of the mean difference is Student t, with df = 4, location = the mean of the fold means and
    scale = sqrt((1/5 + rho/(1 - rho)) s^2).
  - The region of practical equivalence is +-1 point, the same for every comparison, condition and dataset
    (for SGRD-390 S-eer it is not used, being secondary).
  - It reports P(ML-DSTA better), P(practically equivalent) and P(worse).
  - A decision is made when one of them is above 0.95; otherwise the result is undecided.
- **3. Effect sizes:**
  - The mean per-subject difference, with a 95% hierarchical bootstrap interval: 10,000 resamples, seed 0;
    folds are resampled with replacement, then subjects within each sampled fold.
  - The matched-pairs rank-biserial correlation, as a point estimate.
- **Reporting:**
  - One appendix table per dataset with every comparison.
  - A summary in the significance section: the counts under each analysis, and every comparison where an
    analysis disagrees with the primary rule.
- **Script:** `sensitivity_stats.py`. It is tested on made-up data first.

### Outcome (computed 2026-11-07, once, as fixed)

- **Test on made-up data first:**
  - planted wins and losses were found by all three analyses;
  - a planted equivalence was called equivalent;
  - a fold-driven effect was firm under the primary rule but not in the mixed or Bayesian analysis;
  - the bootstrap interval missed the true value in the fold-driven case, but the mixed model's interval
    covered it.
- **Real data, per dataset:**

| Dataset | Primary firm (ahead/behind) | Mixed, Holm < 0.05 | Bootstrap CI excludes 0 | Bayesian better/equiv./worse/undecided |
|---|---|---|---|---|
| UCI HAR (44) | 16/0 | 0/0 (9 with raw p < 0.05) | 22/0 | 3/0/0/41 |
| WISDM (44) | 2/10 | 0/0 (5 with raw p < 0.05) | 1/9 | 0/0/1/43 |
| SGRD-390 (33) | 29/4 | 24/0 | 28/4 | 25/0/2/6 |

- **Direction:** no analysis reverses a firm result.
- **Equivalence:** no comparison reached practical equivalence.
- **Non-converged fits:** 14 mixed-model fits (UCI HAR 6, WISDM 8) did not converge. All gave finite estimates
  with raw p > 0.02, so none affects the counts.
- **Reading:**
  - With five folds and Holm over 44, fold-level inference cannot confirm the UCI HAR and WISDM differences.
    The smallest raw p is 0.006, against a Holm threshold of 0.0011.
  - SGRD-390, with 78 subjects per fold, confirms most of them.
- **Paper:**
  - Section `sec:stats`: three paragraphs.
  - The testing procedure, Discussion, Limitations and Conclusion: one sentence each.
  - Appendix B, Tables A2-A4, generated by `sensitivity_stats.py`.
  - Two references: Corani and Benavoli 2015; Benavoli et al. 2017.
  - The paper compiles at 38 pages.

## What an identification score measures (noted 2026-11-07)

- **Found:** Figure 5's SGRD-390 50-way panel shows one tight cluster of subjects per fold.
- **Cause, checked in `strict_eval.py`:** `collect` and `cross_episode` draw queries for every identity of an
  episode, and the score is the accuracy over all of them. A subject's identification score is therefore the
  mean accuracy of the episodes built around that subject. Only 1 query in N_way is the subject's own. Subjects
  of a fold appear in each other's episodes, increasingly so with gallery size.
- **Activity recognition is not affected:** all of its queries are the test subject's.
- **Not a bug:** this is the usual few-shot scoring, unchanged since the protocol was fixed. No number changes.
- **Paper:** the meaning of the score is now stated in the testing procedure (Section `sec:testing`), the
  captions of Figures 3 to 5, the per-subject paragraph and the significance section. It is one more reason
  the subject-level tests are optimistic, and the fold-level sensitivity analyses address it.

## Fusion study: is DSTIM needed? (fixed 2026-11-07, before any of it was run)

- **Why:**
  - A review (pasted by the author) asks why DSTIM is needed, given that the two-fold ablation puts
    concatenation ahead.
  - It asks for parameter-matched concatenation, gated fusion and FiLM fusion against DSTIM; a check on
    over-parameterization and optimization stability; parameter counts and compute; and the ablations on all
    five folds.
  - Status: the author's decision ("Yes, prepare it"). Nothing below has been run.
- **Already available, not re-run:**
  - On five folds, B, F and H: DSTIM with k = 2 (the reported model, `reply_core.csv`), concatenation with
    k = 2 and with k = 1, and DSTIM with k = 1 (`reply_select.csv`).
  - Parameters and time per episode, measured on the laptop on 2026-11-07, with no training: DSTIM 483k / 399k
    parameters (UCI HAR / WISDM), concatenation 253k / 168k, temporal stream 103k / 101k, spectral stream
    150k / 67k. On one 125-window episode, forward takes 6.2 ms for DSTIM and 6.1 ms for concatenation;
    forward plus backward takes 18.4 ms and 15.6 ms.
- **New variants:** each is trained and scored exactly like the reported ML-DSTA; only the fusion changes.

| Tag | Fusion of z_t and z_f | L_cons | Purpose |
|---|---|---|---|
| concatmlp | [z_t; z_f], then Linear(256, 600), GELU, Linear(600, 128), LayerNorm | 0 | parameter-matched concatenation: 231,384 fusion parameters against DSTIM's 231,040 |
| gated | g = sigmoid(MLP([z_t; z_f])), with MLP 256 -> 128 -> 128; z = LN(g * z_t + (1 - g) * z_f) | 0 | gated fusion |
| film | two-way FiLM, z'_t = gamma_t * z_t + beta_t and z'_f = gamma_f * z_f + beta_f; z = LN(z'_t + z'_f) | on z' | FiLM fusion: DSTIM without blending, attention or interaction |
| noblend | DSTIM with each stream's own gamma instead of gamma_shared | on z' | one part removed |
| noattn | DSTIM with a_t = a_f = 1 | on z' | one part removed |
| nomult | DSTIM without the W_m interaction term | on z' | one part removed |
| nocons | DSTIM with rho = 0 | 0 | separates the consistency loss from the fusion, since concatenation has none |

- **Seeds** (optimization stability): DSTIM and concatenation (k = 2) are each retrained with training seed
  offsets 1 and 2.
  - The episodes are unchanged. Together with the existing runs, this gives three seeds each.
  - Instability is read as the spread across seeds of each fold's score, compared with the gap between the two
    fusions.
- **Five-fold versions of the two-fold ablations:** temporal (temporal stream only), spectral (spectral stream
  only), steps0 (no inner loop), sup (supervised loss), shared (one encoder), and nograv (no total-acceleration
  channels, UCI HAR only). The k = 1 variant already has five folds.
- **Common to every run:**
  - UCI HAR and WISDM, 5 subject folds, 100 episodes, conditions B and F, the separate rule (the shared rule
    for shared), and pre-training batch 128.
  - The same per-subject episode seeds as every other run.
  - Training is logged per epoch: training loss, gradient norm, and validation B and F. The log is used only to
    describe stability.
- **Analysis, fixed now:**
  - For each variant and dataset, B and F: mean and 95% CI over test subjects; difference from the reported
    ML-DSTA with the primary rule (Wilcoxon-Pratt, at least 4 of 5 folds); and the three fold-level analyses of
    "Sensitivity analyses".
  - Holm is applied within this study, over variants x {B, F} per dataset.
  - Plus parameter count and time per episode.
  - Reported in full whatever it shows. DSTIM is not replaced by any variant on these test results.
- **Paper:**
  - The ablation table becomes five-fold, with a parameter and compute column; it states that the reported
    model is unchanged.
  - The framing of DSTIM follows the result.
- **Where:** Kaggle, GPU T4 x2, in two queues, in two sessions if needed. Unfinished runs resume
  (`--resume-partial`). Laptop folds can take part of the queue; each variant writes its own file,
  `results_audit/fusion_<tag>.csv`.

### Implementation and checks (2026-11-07, before any fusion-study run)

- **Code:**
  - `mldsta_paper.py`: DSTIM gains switches for blending, attention and the interaction term, plus
    `GatedFusion`, the `concatmlp` variant, and an optional gradient-norm record in `gait_meta_step`.
  - `strict_eval.py`: `--consistency-weight`, `--train-seed-offset` (training seed only) and `--log-training`.
    The WISDM path now uses `os.path.join`, so it also works on Linux.
- **The reported model is unchanged:** for full, concat, temporal and spectral, the weights from the same seed,
  the output and L_cons are identical, checked against the file as it was before the change.
- **Fusion parameters:**

| full | concatmlp | noblend | nomult | noattn | film | gated | concat |
|---|---|---|---|---|---|---|---|
| 231,040 | 231,384 | 181,632 | 214,656 | 165,120 | 99,328 | 49,664 | 512 |

- **Smoke test:** all 17 run types were tested on UCI HAR fold 1, with 1 meta-epoch and 2 episodes. Exit 0, 6
  `_done` rows each, and the per-epoch log lines present. No score was used.
- **Runner test (laptop):** one run started, stopped at the time limit and was zipped; the test files were
  deleted.
- **Bundle:** `kaggle_fusion.zip`, 42.2 MB, 43 files, forward-slash paths. It holds the code (hash-identical to
  the laptop's), the UCI HAR Inertial Signals, labels and subjects, the WISDM v1.1 raw file, and `higher`.

### Outcome (Kaggle 2026-11-07/08, one session; analysis run once, as fixed)

- **Data:** all 17 runs are complete: 66 `_done` rows each, and 30 for nograv. There are no NaN, no duplicates
  and no errors. A full-encoder run took 82-96 min on a T4. Results are in `results_audit/kaggle_fusion_s1/`,
  and the analysis in `fusion_analysis.py`, `results_audit/fusion_study.csv` and `fusion_seeds.csv`.
- **Firm results (primary rule, Holm over 38 / 36 comparisons):**
  - Variant ahead of the reported ML-DSTA: concatenation in UCI F (+3.9; +4.8 with seed 1, +1.9 n.s. with
    seed 2); noblend in UCI F (+2.7); sup in UCI F (+5.4); spectral in WISDM F (+2.5).
  - Reported ML-DSTA ahead:
    - nocons, in UCI F (-4.9) and WISDM F (-2.7);
    - nomult, in UCI F (-3.9);
    - steps0, in UCI F (-7.1);
    - shared, in UCI B (-2.9) and UCI F (-5.7);
    - nograv, in UCI B (-6.8) and UCI F (-7.3);
    - spectral, in UCI B (-3.3);
    - sup, in WISDM F (-3.3).
  - Everything else is not firm, including every fusion variant on WISDM.
- **Parameter-matched concatenation:** 59.8% against 65.8% in UCI F (-6.0, Holm p = 0.026, only 3 of 5 folds,
  so not firm) and -1.7 in WISDM F. Concatenation with an MLP as large as DSTIM is worse than plain
  concatenation; the added fusion parameters do not help.
- **Seeds (three each), identification:**
  - The mean concatenation-minus-DSTIM gap per fold is +5.2 on UCI HAR, positive in all five folds, and -0.1 on
    WISDM.
  - The per-fold spread over seeds is larger for DSTIM: SD 4.3 against 3.1 on UCI HAR, and 3.7 against 1.7 on
    WISDM.
  - The reported DSTIM seed is the best of its three on UCI F (65.8, against 61.7 and 64.8).
- **Activity recognition:** no fusion variant differs firmly. The Bayesian test calls concatmlp, gated and nomult
  practically equivalent to DSTIM on UCI B.
- **Fold-level analyses:** no comparison is significant in the mixed model after Holm. Apart from those UCI B
  equivalences and nograv (worse, UCI B), the Bayesian test is undecided.
- **Training logs:** no NaN and no divergence; early stopping falls at 16-18 epochs for every variant. Gradient
  norms are higher with DSTIM: median 1.9-2.0 for the activity encoder against 0.7 for concatenation, and 4.5
  against 2.7 for identification.
- **Two-fold against five-fold:**
  - Concatenation on UCI F: +3.3 -> +3.9.
  - Temporal stream only, UCI F: -6.0 -> +2.0. The two-fold reading is reversed.
  - No inner loop, UCI F: -1.6 -> -7.1.
  - Supervised loss: +2.4 / -3.6 -> +5.4 / -3.3.
  - k = 1: -4.0 / +7.2 -> -2.0 / +4.2.
- **Reading:**
  - DSTIM is not supported as better than concatenation. Concatenation is better in UCI HAR identification and
    level elsewhere.
  - DSTIM's extra parameters do not help: parameter-matched concatenation is worse still.
  - DSTIM's consistency loss is the one part with firm support on both datasets (-4.9 and -2.7 without it).
  - DSTIM varies more across seeds, and its reported seed is at the top of its range on UCI HAR
    identification.
  - The reported model is not replaced, as fixed.
- **Correction:** nomult in UCI F is -3.85, which rounds to -3.8 in the paper (the first summary said -3.9).

### Paper updated (2026-11-09, author's decision "Yes, update paper")

- **Tables:** `fusion_tables.py` writes both from `fusion_study.csv` and `fusion_seeds.csv`; nothing is recomputed.
  - `table_ablation5.tex` replaces the two-fold Table `tab:ablation_rev` (same label). It has all 18 variants on
    five folds, a fusion-parameter column, `*` for firm and a dagger for Holm < 0.05 with fewer than 4 folds.
  - `table_seeds.tex` (`tab:seeds`): three seeds of DSTIM and of concatenation, the spread, and the gap.
- **Section "Ablation Study and Fusion Comparison":** design, the fusion variants, parameters and time per
  episode, then the fusion, seeds and optimization, and streams and training results, and the fold-level
  analyses. It closes by stating that the reported model is unchanged.
- **Framing:** DSTIM is described as tested and not more accurate than concatenation; the consistency loss is
  the part that helps. Changed in:
  - the abstract (200 words);
  - the introduction's results paragraph;
  - contributions 1 and 5;
  - the novelty bullet on the two streams;
  - a pointer in the method section;
  - the Discussion;
  - the Conclusion and future work.
- **Statements tied to the two-fold numbers:**
  - the orientation control now gives -7.3 and -6.8, in all five folds;
  - the configuration-selection section says the two-fold ablation motivated it;
  - `sec:stats` says the ablation has its own Holm correction;
  - Limitations drops "two of five folds" and adds the single-seed caveat (seed SD 3.7-4.3 points).
- **Build:** 41 pages, no undefined references.

## Meta-learning study: does the inner loop earn its place? (fixed 2026-11-09, before any of it was run)

- **Why:**
  - A review (pasted by the author) asks whether identification benefits from meta-learning or only from
    supervised representation learning and support-set matching.
  - It quotes the superseded two-fold ablation. On five folds:
    - no inner loop: UCI F -7.1 (firm), WISDM F +1.7;
    - supervised loss without adaptation: +5.4 and -3.3 (both firm);
    - 0 to 10 test-time steps: +1.2 and +1.4.
  - It asks for:
    1. a tuned supervised encoder with the same architecture and adaptation;
    2. first-order MAML or another simpler scheme;
    3. several adaptation learning rates and step counts;
    4. adaptation cost and gain;
    5. why meta-learning is kept.
  - Status: the author's decision ("Yes, prepare it"). Nothing below has been run.
- **Already available, not retrained:**
  - the reported models (`results_audit/models/<ds>_mldsta_<seed>.pt`);
  - the no-inner-loop models from the fusion study (`fusion_models/<ds>_steps0_<seed>.pt`).
- **New identification encoders** (UCI HAR and WISDM, 5 folds):
  - Only the identification encoder is trained; activity recognition has no inner loop.
  - Everything is as for the reported identification encoder except the training objective: the same
    pre-training, 30 epochs of 50 steps, early stopping, SWA, and selection on validation identification (F)
    with the standard adaptation (5 steps, lr 0.01).
  - `fomaml`, first-order MAML:
    - the inner loop as reported (5 SGD steps at lr 0.01 on the support set), run on a copy of the encoder;
    - the outer loss is taken at the adapted weights, and its gradient there is applied to the initial
      weights, with no second-order terms.
  - `sup<loss><lr>`, supervised training. Each step is one batch:
    - 125 dynamic windows from the training subjects (the size of an episode), not augmented, as ML-DSTA's
      support sets are not (`augment_gait_support` is False);
    - the loss runs over all training identities, plus rho L_cons;
    - `ce`: a linear head with cross-entropy, the loss of the existing supervised variant;
    - `arc`: a sub-center ArcFace head with k = 2, and the same scale and margin schedule as ML-DSTA's
      outer loss;
    - Adam with lr 3e-4, 1e-3 or 3e-3 and weight decay 1e-4: six configurations.
  - **Tuning (sup-tuned):** in each fold, the configuration with the highest mean validation identification
    is kept. It is scored in F with the standard adaptation, on the validation subjects, 50 episodes each.
    Ties go to the first in the order ce 1e-3, ce 3e-4, ce 3e-3, arc 1e-3, arc 3e-4, arc 3e-3.
- **Adaptation grid:**
  - **Models:** the reported ML-DSTA, steps0, fomaml and sup-tuned.
  - **Episodes:** condition F with the paper's episodes, 100 per test subject; and 50 per validation subject.
  - **Settings:** inner learning rate 0.003, 0.01 or 0.03. Each episode is scored after 0, 1, 5, 10 and 20
    steps of one adaptation per learning rate. "0 steps" is read from the lr 0.01 adaptation.
  - **Choice:** for each model and fold, the cell with the highest validation mean. Ties go to (0.01, 5), then to
    fewer steps.
  - **Check:** the reported model's (0.01, 5) cell should reproduce the paper's F scores to within episode noise
    (the random numbers are drawn in another order). The mean absolute per-subject difference is reported.
- **Comparisons:** F, test subjects, the primary rule, and Holm over these 8 per dataset.
  1. sup-tuned against the reported model, both with the standard adaptation.
  2. sup-tuned against the reported model, each with its validation-chosen adaptation.
  3. fomaml against the reported model, standard adaptation.
  4. steps0 with the standard adaptation against the reported model. This separates meta-training from
     adaptation at test time.
  5.-8. The adaptation gain of each of the four models: its chosen cell minus its 0 steps.
- **Also reported:**
  - the three fold-level analyses of "Sensitivity analyses";
  - the full grid of means, as description.
- **Cost** (laptop, GTX 1650, measured without training):
  - time per identification episode at 0, 1, 5, 10 and 20 steps;
  - time per training step and peak GPU memory for second-order MAML, first-order MAML, no inner loop and the
    supervised step;
  - training wall-clock time, from the logs.
- **Fixed now:**
  - The reported model is not replaced, whatever these results show.
  - Everything is reported in full.
  - The paper's text on meta-learning follows the result.
- **Known limits:**
  - one training seed per model;
  - the supervised encoder is tuned over six configurations per fold, while ML-DSTA's outer learning rate is
    not.
- **Where:** Kaggle, GPU T4 x2, one queue, resumable. Fold models are saved.

### Implementation and checks (2026-11-09, before any meta-learning-study run)

- **Code:**
  - `mldsta_paper.py`: `gait_fomaml_step`, `SupHead` (ce or arc) and `gait_sup_step`, plus the `CONFIG` keys
    `gait_training`, `sup_loss` and `gait_lr`.
  - `strict_eval.py`:
    - `--gait-training`, `--sup-loss`, `--gait-lr`;
    - `--id-only` (identification encoder only) and `--train-only`;
    - `--choose-tags` (per fold, the candidate with the best validation F, ties to the first);
    - `--adapt-grid` (`adapt_grid_scorer`) and `--val-episodes`;
    - grid rows `<model>_gLLLsSS`, kept with their fold's `_done` row.
  - Backups: `strict_eval_before_meta.py` and `mldsta_paper_before_meta.py` in the session scratchpad.
- **The reported model is unchanged:** one UCI HAR fold (1 meta-epoch, 3 episodes) was trained with the old and
  the new code. The saved activity and identification weights, under both rules, and the result rows are
  identical.
- **The grid scorer is exact:** with the grid "0.01; 5" and `--fixed-score-seed`, the per-subject F scores
  equal those of the standard scorer exactly, on all 6 subjects.
- **First-order step:** on random data, all 39 parameter tensors move, and the change under SGD with lr 1 equals
  an independently computed gradient at the adapted weights (max difference 6e-8).
- **Smoke test** (fold 1 of both datasets; 1 meta-epoch, 3 episodes per epoch, 2 test and 2 validation episodes):
  - fomaml, supce1e3, suparc3e3, suptuned (choosing between the two) and steps0 all exit 0, with no traceback;
  - the reported grid was tested on UCI HAR fold 1;
  - every test subject has all 13 cells, and the validation rows and the choice file are written;
  - no NaN and no duplicates. No score was read.
- **Cost** (`meta_cost.py`, GTX 1650 Max-Q, `results_audit/meta_cost.txt`):

| Identification episode | 0 steps | 1 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| time (ms) | 37.9 | 79.9 | 252.2 | 464.3 | 903.0 |
| peak memory (MB) | 24 | 73 | 73 | 73 | 73 |

| Training step | second-order MAML (paper) | first-order MAML | no inner loop | supervised, batch 125 |
|---|---|---|---|---|
| time (ms) | 537.2 | 262.3 | 61.5 | 22.5 |
| peak memory (MB) | 520 | 111 | 112 | 124 |

- **Run time estimate:**
  - A grid episode takes about 3.2 s on the laptop (three 20-step adaptations and 13 scorings).
  - About 8,850 episodes per model, so about 8 h per model on the laptop and roughly 4 h on a T4 (assumed to be
    about twice as fast).
  - Four grid models plus the trainings come to about 20 T4 GPU-hours, so two Kaggle sessions on 2 x T4, or one
    if the laptop takes one grid model.
- **Bundle:** `kaggle_meta.zip`, 167.1 MB, 63 files, forward-slash paths.
  - The code is hash-identical to the laptop's.
  - `models_in/` holds the 10 reported and the 10 steps0 fold models.
  - A runner test (one run stopped at the time limit, then zipped) worked; its output was deleted.

### Where each run goes (author's decision 2026-11-09: "Kaggle plus laptop")

- **Laptop:** steps0 (the adaptation grid on the fusion study's no-inner-loop models), started 2026-11-09 08:42
  with `run_meta_laptop.ps1`. It writes `results_audit/meta_steps0.csv`, `_val.csv` and `.log`, and is
  resumable by running the script again.
- **Kaggle:** the other nine runs. `run_kaggle_meta.py` skips steps0 unless it is named in `--only`.
  - The bundle was rebuilt without the steps0 models: `kaggle_meta.zip`, 104.7 MB, 53 files.
- **Laptop run stopped** (author's instruction "stop now", 2026-11-09, a few minutes after the start): no result
  row had been written. It can be restarted with `run_meta_laptop.ps1`.
- **Note:** the two machines have different GPUs and library versions (as for SGRD-390), so the steps0 rows and
  the Kaggle rows can differ slightly in floating point. Every comparison is within a model's own rows or
  against the reported model's rows from Kaggle.

## Paper reframed as an evaluation study (2026-11-09, author's decision "Reframe as evaluation")

- **Why:** a critique (pasted by the author) says that the paper proposes a model whose ablations do not support
  its main design ideas: DSTIM, the two streams, and meta-learning against supervised training. Checked against
  the results, it is largely right.
  - Two of its points are overstated:
    - the supervised loss is firmly worse on WISDM (-3.3);
    - activity-aware scoring helps six of the eleven baselines, not all.
- **What changed (text only; no result, table or analysis changed):**
  - **Title:** "Few-Shot Activity Recognition and Subject Identification from Inertial Signals under Strict
    Subject-Independent Evaluation: Spectro-Temporal Meta-Learning against Eleven Baselines".
  - **Abstract** (200 words): it leads with the protocol and the 31-48 point effect, and states that the
    ablations do not support ML-DSTA's design ideas. **Keywords:** adds "Evaluation Protocol" and
    "Subject-Independent Evaluation".
  - **Introduction:**
    - two questions now motivate the work: how much accuracy survives a strict protocol, and whether
      spectro-temporal fusion and meta-learned adaptation beat simpler alternatives;
    - ML-DSTA is "a model built to combine these design ideas", tested part by part;
    - the results paragraph leads with the protocol effect;
    - the contributions are, in order: protocol, benchmark, controls, the test of the two design ideas
      (negative), and activity-aware scoring (post hoc).
  - **Corrected sentence:** "the ablations support the meta-learned inner loop on UCI HAR" was misleading. It
    now says the inner loop matters only against meta-training without it, and that meta-training as a whole is
    not better than supervised training on UCI HAR.
  - **Removed tension:** "rather than resolving the conflict between them" is gone from the introduction.
    Section 3 still says the conflict is avoided, and the Discussion says so too.
  - **Related work:** "Novelty of the work" is now "What this work adds", and its fusion and meta-learning
    bullets state the negative results. The Table 1 caption no longer says "proposed".
  - **Method section:** retitled "The Model under Test: ML-DSTA".
  - **Discussion:** it leads with the protocol and the controls. The design-ideas paragraph states that neither
    idea is supported, that the strongest methods are supervised CNNs without either, and that separate encoders
    avoid rather than resolve the conflict.
  - **Conclusion:** it leads with the evaluation. It states the negative design results and recommends testing
    design choices under a strict protocol, against simple alternatives and over seeds. Future work adds a tuned
    supervised encoder with the same adaptation.
- **Build:** 42 pages, no undefined references.
- **Meta-learning study:** still prepared (`kaggle_meta.zip`) and not run. Under this framing it settles whether
  meta-learning beats supervised training with the same adaptation; it is no longer central.
- **Meta-learning study deferred** (author, 2026-11-09: "run it later"). `kaggle_meta.zip` (Kaggle, 9 runs) and `run_meta_laptop.ps1` (steps0) are ready as they are; the plan and the analysis above stay fixed.

- **Introduction revised** (2026-11-09, after a review of Section 1): the evaluation is the main gap, with three research questions (protocol effect; what the identity signal depends on; whether fusion and meta-learning help); a paragraph on what each dataset adds; ML-DSTA described as the model investigated, not a solution; contributions ordered protocol, benchmark, dependence analysis (main), then ablations and activity-aware scoring. 'GAIT-UI' replaced by 'subject identification'. No result changed.

- **Related work restructured** (2026-11-09, after a review of Section 2): four subsections (activity recognition; identification and gait biometrics; few-shot and meta-learning; subject-independent evaluation and leakage); Table 1 replaced by a table of each work's split, window overlap, unseen identities, few-shot setting and metric. Protocols checked in the full text: IDNet, DeepSense, DeepConvLSTM, Kang et al., Alotaibi and Alotaibi, Taha et al.; from abstracts only: Alawneh et al., Buriro et al., Vettoruzzo et al. Correction: Taha et al. recognize gender, age, weight and height, not individuals (the earlier text said individuals). Cells for papers without open full text are marked '?' for the author.

- **Table 1 filled from full texts** (2026-11-09; PDFs supplied by the author in refs_pdfs): MC-CNN-GRU, iSPLInception, Hybrid DL, WISNet, Seelwal, Buriro, Alawneh, Mekruksavanich, Vettoruzzo, Jahangir. Findings that changed the text: MC-CNN-GRU and iSPLInception split by subject; Jahangir et al. describe LOSO but also a random 5-fold split; Alawneh et al. split samples at random (closed set); Buriro et al. use chimeric users with a per-user temporal split; WISNet also reports WISDM. Still '?': AMC-CNN, SMO-DNN, Lakshmi and Barathy.

- **Table 1 complete** (2026-11-09): AMC-CNN (sets not described; DOI 10.1109/ACCESS.2022.3192452 added), SMO-DNN (UCI HAR split at random 70/30), Lakshmi and Barathy (held-out subjects; their KU-HAR split '1-24 against 25-30' is reported as stated, although KU-HAR has 90 subjects). No '?' cells or author note remain in Table 1.

- **Section 3 audited and revised** (2026-11-09, after a technical review): checked against mldsta_paper.py and strict_eval.py. Terminology fixed (dual-stream encoder, E_act, E_id, ML-DSTA = framework; not a jointly trained multitask network). DSTIM described as the fusion design under evaluation; stated that gamma and beta are unconstrained (raw linear outputs, may be negative), why the scale is shared and what W_m does, each with its ablation result. Meta-learning split into prototypes (k-means, recomputed at every step; gradients through means, not assignments), meta-training (Eqs. sgd and new eq:outer, second order via higher), test-time adaptation (support only, no graph) and the inner loop's contribution. ArcFace loss rewritten with an explicit denominator (new eq:angle). Where L_cons is computed is listed per stage. The supervised-vs-meta dataset dependence is reported as unexplained, with the confounds of the mldsta_sup variant (CE, batch 256, no SupCon, no L_cons, nearest-mean scoring without adaptation, sub-centers or augmented copy). Figure equation numbers now use \ref. No result changed.

- **Section 4.1-4.3 revised** (2026-11-09, after a review): dataset limits gathered in one paragraph (day statement kept); new reproducibility table tab:repro (laptop versions are the current environment, not logged per run; Kaggle versions from the run logs; seeds 42 / 42+1000u from strict_eval.py; machine per run). Correction: the paper said only SGRD-390 folds 2-5 ran on Kaggle; most ablation variants and the seed repeats did too (kaggle_fusion_s1), now stated in the table and the limitations. Baselines section states they are protocol-aligned re-implementations, not reproductions. GenAI disclosure left to the author.

- **Sections 4.4-4.11 revised** (2026-11-10, after a review): testing procedure defines subject-independent folds, test/validation/training subjects, familiar vs unseen distractors, and non-overlapping vs random sampling (shared-model and shared-query caveat kept). Protocol effect decomposed from Table tab:protocol_rev: total fall 31.0-48.4 points over 24 method-dataset pairs; overlap alone 2.7-28.1; unseen distractors 9.6-44.6; unseen distractors > half the fall in 20 of 24 pairs (median 80%). Stated in results, discussion, introduction, conclusion and abstract (now 198 words). Discussion says 'subject identification from inertial signals, not a validated gait biometric', with the EER qualification. SGRD table caption (and sgrd_analysis.py) no longer says 'gait identification'.

- **Sections 4.12-4.16 and conclusion revised** (2026-11-10, after a review): ablation opens as a test of architectural assumptions and ends with a four-point summary (DSTIM not better, 3-seed mean favours concat by 5.2; meta-learning dataset-dependent and confounded; consistency loss and separate encoders helped; elaborate parts give no consistent gain). Activity-aware rule labelled exploratory and validation-selected in Sections 3.5, 4.14, discussion, contributions and conclusion, with 'does not close the WISDM gap' and the one-shot limit. Discussion gains a statistics paragraph: 18 firm leads / 10 firm losses of 88 by the primary rule, none significant in the mixed model, 4 decided by the Bayesian test, none equivalent; SGRD-390 24/29 leads hold. Conclusion and introduction say 'inconclusive' for UCI HAR and WISDM. No result changed.

- **Title and abstract reframed** (2026-11-10, after a review asking that the benchmark and protocol, not DSTIM or meta-learning, be the main contribution): title now ends 'A Twelve-Method Benchmark and a Test of Spectro-Temporal Meta-Learning'; abstract presents twelve benchmarked methods with ML-DSTA 'to test two design ideas', and calls activity-aware scoring exploratory (199 words). cover_letter.md still has the original title and framing.

- **Statistical wording made consistent** (2026-11-10, after a review): a 'Wording' item in the testing procedure defines 'more accurate/higher/ahead' as numerically higher means, 'firmly' as the primary rule, 'significant' as always tied to its named procedure, 'level' as no difference detected; the statistics item adds that on UCI HAR and WISDM firm means consistent in direction, not established. Every unqualified 'significant' in the results now names its test; the main-comparison paragraph opens by saying none of its differences is significant in the mixed model; HHAR/RealWorld/MotionSense p-values are labelled uncorrected Wilcoxon, no dependence-aware analysis; conclusion notes five folds are a limited basis for inference.

- **Non-claims made explicit** (2026-11-10, after a review): search for robust/reliable/continuous authentication/biometric identification found no such claims; the discussion now states the results show none of a robust gait biometric (no recording dates), reliable continuous authentication (verification results) or general-purpose biometric identification (closed-set, at most 50 identities).

- **Activity-aware rule kept secondary** (2026-11-10, after a review): the three remaining unlabelled mentions (introduction method and results paragraphs, 'What this work adds', Section 3 framework definition) now call it exploratory and not part of the design under test.

## Self-inclusion check: leave-one-out prototypes in the inner loop (fixed 2026-11-10, before any run)

**Why (reviewer, point A):** in every inner-loop step, each identity's k = 2 sub-center prototypes are the k-means means of its support embeddings, and the same support windows are scored against them. A window is part of the mean it is scored against (about 1/7 of it with K = 15), gradients flow through the means, and with one window per identity the window is its own prototype. Queries are not involved, so there is no leakage into test scores, but the support objective is partly circular.

**Leave-one-out (LOO) support loss:** the k-means is run exactly as now (same code, same random draws), and its assignments are kept. For support window i of identity c, assigned to sub-center l with n_l members, the own-identity prototypes are: sub-center l recomputed without i, (n_l * mean_l - z_i) / (n_l - 1), dropped when n_l = 1; the other sub-center unchanged. When the identity has at most k windows (windows are the prototypes), the own prototypes are the other windows. When no own prototype is left (one window per identity), the window keeps the standard, self-inclusive term. Other identities' prototypes are unchanged. The score, margin (0), scale (30) and the consistency term are as now; only the own-identity cosine changes. Applies to every inner-loop step, in meta-training and at test time. The prototypes for scoring queries after adaptation are unchanged (all support windows).

**Runs (UCI HAR and WISDM, 5 folds, the paper's episodes, condition F only, 100 episodes per test subject):**
- **looT (test time only):** the reported fold models (`results_audit/models/*_mldsta_*.pt`), adapted with the LOO support loss (5 steps, lr 0.01), scored as now.
- **looR (retrained):** the identification encoder meta-trained with the LOO inner loop (`--id-only`, everything else as the reported model, same training seeds), then scored with LOO adaptation.
- **looRstd (descriptive):** the looR models scored with the standard adaptation, to separate the training effect from the test-time effect.
- Reference: the reported ML-DSTA's F scores on the same episodes (the main results). The grid scorer at (0.01, 5 steps) was shown to reproduce them exactly.

**Analysis, fixed now:** per dataset, two primary comparisons with the reported ML-DSTA in F: looT and looR. Wilcoxon-Pratt over test subjects, Holm over the two comparisons of each dataset; firm = Holm p < 0.05 and at least 4 of 5 folds in the same direction. Sensitivity, as elsewhere: mixed model (fold random intercept), Bayesian correlated t-test on fold means with ROPE of 1 point, hierarchical bootstrap. looRstd is reported without a test. The one-shot condition is not run: LOO is undefined there, and the paper states that the one-shot inner loop is fully self-inclusive. Results are reported to the author before any paper edit; during the runs only row counts are read.

**Paper, whatever the result:** a limitation sentence on self-inclusion; the inner loop is not presented as a demonstrated advantage.

### Implementation and checks (2026-11-10, before any full run)
- `mldsta_paper.py`: `CONFIG['loo_inner']` (default False); `inner_support_loss` replaces the two-line support loss in every inner loop (GaitAdapter, the higher eval path, gait_meta_step, gait_fomaml_step) and in `strict_eval.adapt_grid_scorer`; `loo_support_loss` and `_subcenters_with_assignment` (the same k-means, same random draws). `strict_eval.py --loo-inner`. Backups in the session scratchpad.
- Checks (`check_loo.py`): with the flag off, the loss equals the old code's for K = 15, 3, 2, 1, and GaitAdapter's adapted weights equal the old code's exactly (deterministic cuDNN; an old-vs-old control is also exact). The LOO loss equals a brute-force recomputation (differences below 1e-6). With one window per identity, LOO falls back to the usual loss. A second-order meta step with LOO is finite.
- Illustration on random embeddings (not data): the usual support loss is 0.16 with K = 15 and 0 with K = 2, the LOO loss 2.75 and 4.81, so self-inclusion makes the support objective much easier.
- Timing (GTX 1650): scoring about 0.5 s per F episode with or without LOO; LOO training about 0.8 s per meta-training episode, about 0.7 min pre-training per fold. Smoke outputs deleted; one smoke log line showed a 5-episode score for one subject, not used.
- Run script: `run_loo.ps1` (looT, then looR, then looRstd). Not started: waiting for the author's go-ahead after the time estimate.

- **Moved to Kaggle** (2026-11-10, author's request): bundle kaggle_loo.zip (53 files, 109.7 MB, forward-slash paths; code hash-identical to the laptop's; models_in = the 10 reported UCI HAR and WISDM fold models; higher 0.2.1; UCI HAR and WISDM raw data). Runner 
un_kaggle_loo.py: looR_uci and looR_wisdm (one per GPU), then looT, then looRstd after both looR runs; output loo_kaggle_out.zip. Local checks: the looT command ran one fold of each dataset from the extracted bundle; the runner started looR_uci and stopped cleanly at a 0.03 h limit with its zip written; no score was read. run_loo.ps1 (laptop) is not used unless Kaggle fails. Expected about 2-3 h on T4 x2 (from the laptop timings and the earlier Kaggle/laptop speed ratio of about 1.3).

### Kaggle session 1 outcome and a bug (2026-11-10; only row counts, NaN/chance counts and training logs read)
- All four runs completed (looR_uci 30, looR_wisdm 36, looT 66, looRstd 66 `_done` rows), in `results_audit/kaggle_loo_s1/`.
- **looR and looRstd are invalid:** the looR training logs show a NaN identification loss and gradient from epoch 1 in every fold, and every looR and looRstd row is exactly 0.2 (chance). These rows are not analysed.
- **Cause:** when k-means leaves a window alone in its sub-center, its leave-one-out center is an exact zero vector. It is masked out of the score, but its normalisation has a NaN second derivative, which the second-order meta-gradient (higher) picks up; first-order adaptation is unaffected. Reproduced on real UCI HAR training episodes (first LOO meta step NaN; standard loss finite for 30 steps). The random-embedding checks had no singleton cluster.
- **Fix:** the zero vector is replaced by a detached non-zero placeholder before normalising; the score is unchanged because that slot stays masked. After the fix, 3 seeds x 40 second-order LOO meta steps on real episodes, with 55 inner-loop k-means calls containing a singleton, stayed finite, and `check_loo.py` passes again.
- **looT is kept:** on 60 real UCI HAR test episodes of fold 1 (9 with a singleton cluster), LOO-adapted weights from the bundle code and the fixed code are identical (max difference 0). looT rows were checked only for NaN and chance values (none).
- **Rerun:** looR and looRstd, with the fixed code, under new names (tag looR2, files `loo2_*`, models `results_audit/loo2_models`) so that session 1's invalid files cannot be resumed by mistake. The analysis is unchanged, with looR2 in place of looR.

- **Rerun bundle** (2026-11-10): `kaggle_loo2.zip` (43 files, 44.2 MB; fixed code hash-identical to the laptop's; no models_in), runner `run_kaggle_loo2.py` (looR2_uci, looR2_wisdm, then looR2std), notebook `loo2_study.ipynb`, output `loo2_kaggle_out.zip`. Local check from the extracted bundle: looR2_uci trained 5 epochs with a finite, falling identification loss (2.26 to 1.39) before the test time limit stopped it; the activity loss is NaN by design in --id-only runs. Expected 1.5-2 h on T4 x2 (session 1: about 9 min training and 2.5 min scoring per fold, at 16 epochs).

### Kaggle session 2 and results (2026-11-11; analysis `loo_analysis.py` run once, as fixed; `results_audit/loo_study.csv`)
- Session 2 (`results_audit/kaggle_loo_s2/`): looR2_uci 30, looR2_wisdm 36, looR2std 66 `_done` rows; no NaN or chance rows; every training log finite; early stopping after 16-19 epochs.
- Condition F, accuracy (%), reported ML-DSTA 65.8 (UCI HAR) and 52.6 (WISDM):

| Run | UCI HAR | diff | folds +/- | Holm p | firm | mixed Holm p | Bayes | WISDM | diff | folds +/- | Holm p | firm | mixed Holm p | Bayes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| looT (LOO at test time) | 66.2 | +0.4 | 4/1 | 0.002 | LOO ahead | 0.13 | undecided (P equiv 0.92) | 53.2 | +0.7 | 5/0 | <0.001 | LOO ahead | 0.08 | undecided (P equiv 0.81) |
| looR2 (LOO in training and test) | 58.8 | -7.0 | 0/5 | <0.001 | reported ahead | 0.03 | reported better (0.96) | 55.0 | +2.4 | 4/1 | 0.04 | LOO ahead | 0.56 | undecided |
| looR2std (descriptive) | 58.2 | -7.6 | 0/5 | | | | | 54.3 | +1.7 | 4/1 | | | | |

- Fold differences: looR2 UCI HAR -4.1, -5.3, -4.4, -7.6, -13.5; WISDM +4.0, +3.4, +11.4, -11.1, +4.2.
- Reading: self-inclusion does not inflate the test-time results (LOO adaptation is level or slightly higher, by less than a point). Retraining with the LOO inner loop changes what is learned, in a dataset-dependent direction: 7.0 points lower on UCI HAR (also in the mixed model and the Bayesian test) and 2.4 higher on WISDM (primary rule only, one fold -11.1). The test-time adaptation choice matters little for the retrained models (looR2 vs looR2std within 0.7). Caveats: one training seed (seed SD of a fold mean 3.7-4.3 points; a retrained copy of the reported model differed by 4.1 on UCI HAR); looR2 trained on Kaggle T4, the reported model on the laptop.
- Not yet in the paper: reported to the author first.

- **Paper updated with the self-inclusion check** (2026-11-11, author's go-ahead): Section 3.3 explains self-inclusion (about 1/7 of the own prototype with K = 15, all of it with K = 1; no query leakage) and the LOO test; 'What the inner loop contributes' cites the training effect; Section 4.12 adds Table tab:loo and a paragraph, and a fifth summary bullet; discussion adds that the inner-loop design is not a demonstrated advantage; new limitation 'Self-inclusive inner loop' (one-shot untestable, post-hoc origin, first run failed and repeated); reproducibility table lists the check among the Kaggle runs. 49 pages.

- **Standings wording** (2026-11-11, after a review confirming the framing): HHAR is 'numerically the most accurate ... which has only nine subjects' in introduction, discussion and conclusion; the discussion says UCI HAR has no convincing statistical lead and that SGRD-390 does not support a general claim of superiority.

- **Short version** (2026-11-11, author's request): `sensors_short.tex` (19 pages, 33 references) and `sensors_short_supp.tex` (20 pages, 31 references), generated by `short_build/build_short.py` from `short_build/main_skeleton.tex`, `short_build/supp_skeleton.tex` and `sensors.tex` (tables, figures and sections copied verbatim; cross-document references via xr-hyper). Main text: protocol inflation and its decomposition (new `table_decomp.tex`, computed from Table tab:protocol_rev: 20 of 24 shares above one half), UCI HAR and WISDM in one table and a paragraph, SGRD-390 with its sensitivity table, devices/positions/recordings and the identity controls. Supplement: ML-DSTA's architecture and training, baselines' deviations and simplified versions, UCI HAR/WISDM per-subject results, robustness, ablation and fusion study (with seeds and the self-inclusion check), configuration selection, activity-aware scoring, and the UCI HAR/WISDM sensitivity tables. No result changed; sensors.tex is unchanged.

- **Seed qualification** (2026-11-11, after a review: seed SD 3.7-4.3 points vs a 1.0-1.4-point SGRD-390 lead): long and short versions now say ML-DSTA's five-way SGRD-390 lead comes from single training runs, is smaller than the seed variation measured (for ML-DSTA only, on UCI HAR and WISDM) and is not an established advantage; MC-CNN-GRU's leads with one window and 50 identities (5.5 and 9.3 points) are noted as larger. Abstracts, SGRD-390 results, discussion, conclusion and limitations updated (long abstract 200 words, short 192). A seed experiment on SGRD-390 is proposed, not run. Timings from the SGRD-390 Kaggle logs: ML-DSTA trains in about 8.5 min per fold; scoring per test subject about 0.3 min for S-5, 0.2 for S-5 K=1, 0.9 for S-20, 2.3 for S-50; MC-CNN-GRU 13-15 min and AMC-CNN 17-20 min per fold for all conditions.

- **Correction from sensitivity_stats.csv** (2026-11-11): on SGRD-390, ML-DSTA's five-way leads over MC-CNN-GRU (1.4) and AMC-CNN (1.0) are not significant in the mixed model (Holm p 0.27, 0.32) and undecided in the Bayesian test; they are two of the five firm leads not confirmed (the others: one-shot over WISNet and Bi-LSTM, 50-identity over WISNet). The mixed model confirmed no SGRD-390 difference below 4.8 points. Both versions said or implied that the SGRD-390 ordering held beyond the subject-level tests; now corrected in results, statistics and discussion.

## New method study, development stage, with the SGRD-390 seed test (fixed 2026-11-11, before any run)

Author's request: "prepare new model to check it along with the previous different seed test run". Plan: a separate planning note (not included). This stage is exploratory: UCI HAR, WISDM and SGRD-390 have all been seen. The confirmatory stage (new data) is not part of it.

**Candidates** (all supervised, separate activity and identification encoders, settings of MC-CNN-GRU: Adam lr 1e-3, weight decay 1e-4, batch 96, label smoothing 0.1, early stopping as for every supervised baseline):
- **C0** `mccnngru`: MC-CNN-GRU as in the benchmark.
- **C1**: C0 with activity-aware scoring (alpha chosen per fold on validation subjects from {0, 0.25, 0.5, 0.75, 1}, as in Part B).
- **C2** `mccnngru_fft`: the MC-CNN-GRU trunk (to its 64-d GRU/BN output) plus a Fourier stream (rFFT magnitude and phase of each channel, Linear to 64, LayerNorm, GELU), concatenated and projected to the embedding; training loss adds rho * L_cons between the two 64-d stream vectors (VICReg-style: lambda_sim 25, lambda_var 25, lambda_cov 1, rho 0.05, as in ML-DSTA). Scored with and without activity-aware scoring.
- **C3** `mccnngru_vc`: C0's architecture; training loss adds rho * L_cons between the 64-d trunk outputs of two augmented views of each batch (amplitude U(0.8, 1.2), Gaussian noise 0.05), same weights. Scored with and without activity-aware scoring.

**Seeds:** each candidate with training seeds 0, 1 and 2 (seed 0 of C0 is the benchmark run; seeds 1 and 2 add 1 and 2 to the training seed only, with the same subject split and validation split). The same applies to the baselines' new `--train-seed-offset`.

**Runs:**
- UCI HAR and WISDM, 5 folds, 100 episodes, conditions D, F, H-gait-k1, H-gait-k5, with activity-aware rows for every alpha (alpha 0 = plain scoring), test and validation subjects: C0 seeds 1, 2; C2 and C3 seeds 0, 1, 2.
- SGRD-390, 5 folds, 100 episodes, conditions S-5 and S-5-k1 (the seed test): ML-DSTA, MC-CNN-GRU and AMC-CNN with training seeds 1 and 2 (seed 0 is the benchmark); C2 and C3 with seeds 0, 1 and 2. No activity-aware scoring (no activity labels).

**Selection (development):** for each dataset of UCI HAR and WISDM, the candidate and alpha with the highest validation-subject F, averaged over the three seeds; ties to the simpler (C0 < C1 < C3 < C2). Test-subject scores are reported for every candidate, not used to choose. The chosen design is then frozen for the confirmatory stage.

**Seed test analysis (SGRD-390):** per method and condition, the fold means of each seed, their standard deviation across seeds, and the seed-averaged comparison of ML-DSTA with MC-CNN-GRU and AMC-CNN (Wilcoxon-Pratt on subject means over seeds, Holm over the four comparisons, firm rule; mixed model and Bayesian test on fold means of the seed averages), and in how many of the 3 x 3 seed pairings ML-DSTA is ahead, per fold.

**Candidate analysis:** per dataset and condition, each candidate (seed-averaged) against C0 (seed-averaged), same tests, Holm over the candidate comparisons of each dataset; descriptive on SGRD-390 for C2 and C3 against C0.

Only row counts are read during the runs; the analysis is run once, after all runs are complete, and reported to the author before any paper edit.

### Implementation, checks and bundle (2026-11-11, before any full run)
- Code: `models.py` MCCNNGRUFFT (C2), MCCNNGRUVC (C3), `consistency_loss`, MCCNNGRU.trunk; `run_baselines.train_supervised` adds `encoder.aux_loss(x)` when present; `strict_eval.py` `--train-seed-offset` for supervised baselines (training seed and post-split rng only; rows and saved models suffixed `_s<k>`), and `--prf` (macro F1, precision and recall per episode, means in `<out>_prf.csv`; supervised scorer, activity-aware scorer, ML-DSTA's standard scorer). Backups in the session scratchpad.
- Checks: MC-CNN-GRU at offset 0 gives the old code's scores exactly (UCI HAR fold 1, 2 epochs, 3 episodes); offset 1 gives other scores under `mccnngru_s1`; with `--prf` accuracy is unchanged and the metrics lie in [0, 1]; both new models give finite gradients and ran end to end with activity-aware scoring; `--prf` works on the activity-aware and ML-DSTA paths. No score was read.
- Bundle `kaggle_newmodel.zip` (44 files, 69.4 MB; code hash-identical; the anonymised `cache_sgrd.npz`, whose only text is "walking" and "SGRD-390", subjects 1-390). Runner `run_kaggle_newmodel.py` (24 runs), notebook `newmodel_study.ipynb`, output `newmodel_kaggle_out.zip`. Local check: the runner loaded SGRD-390 from the cache, started a run, stopped at a 0.04 h limit and wrote its zip.
- Timing (laptop GTX 1650, one fold): SGRD-390 S-5 and S-5-k1 with 10 episodes, C2 2.1 min, C3 5.0, AMC-CNN 12.9; UCI HAR and WISDM with full scoring, C2 2.1 and 3.5 min. ML-DSTA on SGRD-390 from the Kaggle logs: about 8.5 min training and 0.5 min of scoring per test subject for the two conditions. Estimate about 23 GPU-hours, about 12 h on T4 x2 (one session and a short resumed one). Not started: waiting for the author.

- **Go-ahead** (author, 2026-11-11: "Run the full bundle"): all 24 runs, including ML-DSTA seed 0 on SGRD-390; `kaggle_newmodel.zip` unchanged. Run by the author on Kaggle.

### Output received and details fixed before the analysis (2026-11-12; only row counts, NaN counts and logs read)
- `newmodel_kaggle_out.zip` (371 MB; two sessions on T4 x2, the second resumed `uw_c0_s1` and `uw_c0_s2` from 59 of 66 subjects, same versions and GPUs, saved fold models reloaded), extracted to `results_audit/kaggle_newmodel/`. All 24 runs complete (SGRD-390 390 of 390, UCI HAR + WISDM 66 of 66); no error or traceback in any log; no NaN or inf in any result file.
- Details the plan above leaves open, fixed now, before any score is computed:
  1. **Seed 0.** Every seed, seed 0 included, is taken from these runs (same code, hardware and session type for all three seeds). The seed-0 reruns are compared with the benchmark rows (SGRD-390: `sgrd_all.csv`; UCI HAR and WISDM: Part B's `actaware_all.csv` and the main table) as a reproduction check, reported descriptively.
  2. **Selection across the two datasets.** If UCI HAR and WISDM choose different candidates, the candidate (with its alpha setting: plain if alpha 0, otherwise the per-fold rule) with the higher validation F averaged over the two datasets, equally weighted, is taken. Ties go to the simpler, as above; among alphas of one candidate, ties go to the smaller alpha. Validation F of a setting: per seed, the mean over validation subjects in each fold, then over folds; then over seeds.
  3. **Holm families.** Candidate analysis: Holm over all candidate x condition comparisons of a dataset (C1, C2, C2 + rule, C3, C3 + rule against C0 on D, F, H-gait-k1 and H-gait-k5: 20 per dataset). The "+ rule" variants choose alpha per fold and per seed on validation subjects, as in Part B, and are then averaged over seeds. Seed test: Holm over the four comparisons (two baselines x S-5, S-5-k1), as above.
  4. F1, precision and recall are reported descriptively (seed-averaged means), never tested.

### Outcome (2026-11-12; `newmodel_analysis.py` run once, as fixed; `results_audit/newmodel_*.csv`)
- **Reproduction.** SGRD-390 baselines: 313-315 of 390 subjects identical to the benchmark (the rest are fold 1, which the benchmark ran on the laptop), mean differences -0.05 to +0.10 points. ML-DSTA is not bit-reproducible (17 and 26 of 390 identical; mean +0.11 on S-5, +0.53 on S-5-k1; largest single subject 5.5 points). UCI HAR and WISDM C0 against Part B / the main table (laptop): mean differences -0.45 to +0.41 points, except WISDM H-gait-k1, -2.0.
- **Selection (validation F, mean over folds and seeds).** Both datasets pick **C0 at alpha 0.5**, i.e. C1, MC-CNN-GRU with the activity-aware rule (UCI HAR 77.9 against 76.0 plain; WISDM 67.9 against 67.0). C2 and C3 are below C0 at every alpha on WISDM and below C1 on UCI HAR. **Chosen design for the confirmatory stage: C1.** C2 and C3 are not taken forward.
- **Test subjects (seed-averaged; candidate minus C0; firm / mixed-model Holm / Bayesian).**
  - C1: UCI HAR D +0.8 (firm ahead), F +2.0 (firm ahead; mixed and Bayesian undecided), H-gait-k1 +0.1 (firm ahead, Bayesian equivalent), H-gait-k5 +3.2 (firm, mixed p 0.003, Bayesian better); WISDM D -0.3 (firm behind, equivalent), F +0.2 (equivalent), H-gait-k1 -0.1 (equivalent), H-gait-k5 +0.4 (undecided).
  - C2: UCI HAR D -2.4 (firm behind), F -0.1, H-gait-k5 +2.2 (firm ahead); WISDM D -8.1, F -2.8 (both firm behind). C2 + rule: UCI HAR F +2.8 (not firm: 3 of 5 folds), H-gait-k5 +4.1 (firm); WISDM D -8.1, F -2.0.
  - C3: behind C0 in 6 of 8 cells, all six firm (UCI HAR D, F, H-gait-k1, H-gait-k5; WISDM D, F); ahead (firm) only on WISDM H-gait-k5 +1.4. C3 + rule: UCI HAR H-gait-k5 +2.7 (firm, Bayesian better); firm behind on D (both datasets), UCI HAR H-gait-k1 and WISDM F.
  - Macro F1 is 0.1-4 points below accuracy (precision above F1, recall equal to accuracy). Orderings of candidates match accuracy except in near-ties (accuracy differences under 1 point), some of which flip.
- **SGRD-390 seed test (accuracy, seed 0-2).** Seed SD of the overall mean 0.1-0.4 points for every method; fold-level seed SD up to 1.1 (S-5) and 2.9 (S-5-k1, ML-DSTA). ML-DSTA minus MC-CNN-GRU and AMC-CNN, seed-averaged: S-5 +1.3 and +1.1, firm ahead (5 of 5 folds), mixed-model Holm p 0.023 and 0.025, Bayesian undecided (P(better) 0.75 and 0.63); ahead in 9 of 9 seed pairings in 4 folds and 6 of 9 in fold 2. S-5-k1 -4.2 and -1.8, firm behind, mixed Holm p 0.008 and 0.037, Bayesian "worse" against MC-CNN-GRU, undecided against AMC-CNN. The Holm family here has 4 members; in the benchmark's analysis it was larger, so the p values are not directly comparable. Descriptive: C2 minus C0 +0.3 (S-5), -2.6 (S-5-k1); C3 minus C0 -0.8, +0.1.

### Confirmatory comparison made precise (2026-11-12, before any confirmatory score is read)
- The chosen design is C1: MC-CNN-GRU (`mccnngru`) with the activity-aware rule, alpha chosen per fold and per seed on WISDM-2019's validation subjects (ties to the smaller alpha), then averaged over seeds 0-2.
- Plain scores (C0 and AMC-CNN) and the rule's scores are taken from the same activity-aware runs (`aa_*`: the alpha-0 rows are plain scoring), so that every comparison uses the same models and episodes.
- **Primary, as fixed:** C1 against C0 and against plain AMC-CNN, condition F, by the success criterion above (both must pass all three tests).
- **Added as secondary (fairness, because the rule can be applied to any method):** C1 against AMC-CNN with the same rule, same tests; reported, not part of the success criterion. Also reported: the protocol-effect replication (C, D, F for every method, from the `std_*` runs and ML-DSTA).

### Confirmatory output received (2026-11-12; only row counts, NaN, duplicate and log checks read)
- Two Kaggle sessions on `mldsta-confirm` (T4 x2, same versions): the first stopped at 11.3 h with `aa_c0_s0` (46 of 51), `aa_c0_s1` (31 of 51), `std_c0_s2` and `aa_c0_s2` unfinished; the second resumed them. Final `confirm_kaggle_out.zip` (358 MB) extracted to `results_audit/kaggle_confirm_out/`. All 25 runs complete (51 of 51); no error in any log; no NaN or inf.
- The two resumed activity-aware runs re-scored the 5 subjects each that were partly written when the first session stopped: 100 duplicated rows in each result and F1 file, 70 in one validation file, all exact copies (checked by equality only). Duplicates are dropped (last kept). This does not change any value.
- Analysis script `confirm_analysis.py`, written before any confirmatory score was read; run once.

### Confirmatory outcome (2026-11-12; `confirm_analysis.py` run once; `results_audit/confirm_*.csv`)
- **Check.** Plain F from the activity-aware runs equals the standard runs exactly (51 of 51 subjects, every method and seed).
- **Primary: not established.** Condition F, seed-averaged, 10 folds:
  - C1 77.7 against C0 77.9: -0.2, 5 of 10 folds ahead, Wilcoxon Holm p 0.57, mixed-model Holm p 0.70, Bayesian undecided (P(better) 0.05, P(equivalent) 0.82). Fails all three tests.
  - C1 against AMC-CNN 75.9: +1.8, 5 of 10 folds ahead (fold differences -6.5 to +12.5), Holm p 0.23, mixed Holm p 0.70, Bayesian undecided (P(better) 0.60). Fails all three tests.
- **Secondary.** C1 against AMC-CNN with the rule: +1.8, 5 of 10 folds, p 0.10, undecided. Descriptive: the rule changes C0 by -0.3 (D), -0.1 (H-gait-k1), +0.2 (H-gait-k5); Bayesian "equivalent" on all three. Alpha chosen per fold was mostly 0.25.
- **All variants, F (seed-averaged):** C0 77.9, C1 77.7, AMC-CNN 75.9, AMC-CNN + rule 75.9, C3 + rule 75.5, C3 75.2, C2 74.2, C2 + rule 74.1; ML-DSTA (seed 0, standard run) 74.9. H-gait-k1: C0 68.0, C1 68.0, C3 67.0, C2 66.2, AMC-CNN 65.6, ML-DSTA 60.3. Seed SD 0.03-1.5 points. Macro F1 is 0.3-3.6 points below accuracy and orders the methods the same way. ML-DSTA's scorer does not record F1 for the activity conditions (A, B, H-har-k1), so those cells are missing.
- **Protocol effect replicated** (standard runs): C (familiar distractors, overlapping windows) 99.3-99.9 for every method; D 93.4-96.9; F 74.2-77.9. Overlap (C - D) 2.9-6.1 points, distractors (D - F) 18.5-19.5 points; distractors account for 76-87% of the fall, more than half for all 5 methods; C > D and D > F in all 10 folds for every method. Activity recognition, random minus chronological sampling (A - B): 3.1-4.7 points.
- **Paper updated** (2026-11-12, author's decision "Yes, update paper"): long version, new Section "Method Study and Replication on WISDM-2019" (Tables `table_method_dev.tex`, `table_confirm.tex`, `table_confirm_protocol.tex`) and the SGRD-390 seed test (Table `table_sgrd_seeds.tex`), all generated by `newmodel_tables.py`; abstract, introduction, discussion, statistics, limitations and conclusion revised. Short version: the replication in the main text, the method study in the supplement.
- **Conclusion of the method study.** No candidate improved on MC-CNN-GRU. C2 and C3 were rejected in development; C1 (the activity-aware rule) was chosen in development but does not improve on plain MC-CNN-GRU on fresh data. Nothing from this study is proposed as a new method. The protocol-effect finding replicates on a further dataset (WISDM-2019) not used in any design.

## New method study, confirmatory stage on WISDM-2019 (fixed 2026-11-12, before any run)

**Data.** WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (Weiss et al., 2019; UCI repository 507), downloaded with the author's approval on 2026-11-11 to `data/WISDM2019/wisdm2019.zip` (295.9 MB, SHA-256 6E0147F1...6E205469). It contains a C++ tool's sources, which are not built or run; only `raw/phone/accel` and `raw/phone/gyro` are read, from the zip. Loader `data.load_wisdm19`: per subject and activity, both sensors sorted, duplicate timestamps dropped, and resampled by linear interpolation to a common 20 Hz grid over the span both cover (raw intervals 20-50 ms, starts up to about 1 s apart); 6 channels (accelerometer, gyroscope); 128-sample windows (6.4 s) at step 64 within each recording; recordings in recording order. 51 subjects (ids 1600-1650), 18 activities, 49,885 windows; walking, jogging and stairs are dynamic (110-165 dynamic windows per subject). Cache `results_audit/cache_wisdm19.npz`. This dataset was not used for any design decision. Whether any WISDM-2019 participant also took part in WISDM v1.1 cannot be checked from the ids.

**Protocol.** As in the paper: subject-independent folds, unseen distractors (the other test subjects of the fold), non-overlapping enrolment and query windows, 100 episodes per test subject. **10 folds** (5-6 test subjects each), so that the fold-level analyses have 9 degrees of freedom. Conditions: A, B, C, D, F, H-har-k1, H-gait-k1; and, with activity-aware scoring at alpha 0, 0.25, 0.5, 0.75 and 1 on test and validation subjects, D, F, H-gait-k1, H-gait-k5. Macro F1, precision and recall recorded throughout (`--prf`).

**Methods.** C0 (MC-CNN-GRU), C2, C3 and AMC-CNN, training seeds 0, 1 and 2; ML-DSTA, seed 0, standard conditions only (it is not part of the success criterion; three seeds with activity-aware scoring would add more than 10 GPU-hours).

**Primary hypothesis.** The candidate chosen in the development stage (UCI HAR and WISDM validation subjects, run on Kaggle now) is more accurate in F than both MC-CNN-GRU (C0 without the rule) and AMC-CNN, averaged over the three seeds. If the chosen candidate uses the activity-aware rule, alpha is chosen per fold on WISDM-2019's validation subjects by the rule of the paper.

**Success criterion (all three, against each of the two baselines).** The firm rule (Wilcoxon-Pratt on seed-averaged subject means, Holm over the two comparisons, at least 8 of 10 folds in the same direction); the mixed model (fold random intercept, Holm over the two) p < 0.05; and the Bayesian correlated t-test on fold means (ROPE +-1 point) deciding "better" (P > 0.95). Anything less is reported as not established. Secondary, descriptive: H-gait-k1, D, and F1, precision and recall.

**Also reported.** The protocol effect on a fresh dataset: C, D and F for every method, with the decomposition of the paper (overlap C - D, distractors D - F).

**Blinding.** Only row counts and NaN or chance checks are read from these runs until the development analysis has chosen the candidate and the choice is recorded here. The confirmatory analysis is then run once. If C0 is chosen, there is no new method to confirm; the protocol replication is still reported.

- **Confirmatory bundle** (2026-11-12): `kaggle_confirm.zip` (20 files, 73.4 MB; code hash-identical; the WISDM-2019 cache, compressed and checked identical). Runner `run_kaggle_confirm.py` (25 runs: ML-DSTA seed 0 standard; C0, C2, C3 and AMC-CNN, seeds 0-2, standard then activity-aware), notebook `confirm_study.ipynb`, output `confirm_kaggle_out.zip`. Local check: the runner loaded WISDM-2019 from the cache, started a run, stopped at a 0.03 h limit and wrote its zip. Timing (laptop, one 10-fold fold, 2 episodes): C2 5.4 min, C3 12.5 min; AMC-CNN estimated at about 37 min from its SGRD-390 ratio to C2 (6.1x), not measured. Estimate about 36 GPU-hours, about 18 h on T4 x2 (two sessions); AMC-CNN is about half. Not started.

## Full 2 x 2 decomposition of the protocol effect: condition E (fixed 2026-11-12, before any E score is computed)

**Reason** (review comment, author's request): the paper's decomposition measures the overlap only with familiar distractors (C - D) and the distractors only without overlap (D - F). The fourth cell, unseen distractors with random sampling (E), was not run for the reported models, so "distractors account for X% of the fall" depends on the order in which the two factors are removed. Condition E exists in `strict_eval.py` (`run_standard`: unseen distractors, random sampling, K = 15, 5-way); it was scored only in pilot runs on models that were later replaced (`strict_eval_perfold*.csv`, `strict_eval_supervised50.csv`), which are not used.

**Runs (scoring only, no retraining).** Saved fold models, the same episode seeds (each condition reseeds with the subject's seed, so adding E cannot change C, D or F):
- UCI HAR and WISDM, 5 folds: ML-DSTA (`results_audit/models`, `UCIHAR_mldsta`, `WISDM_mldsta`) and the 11 baselines (`results_audit/baselines`, the reported, restored versions); conditions C, D, E, F.
- WISDM-2019, 10 folds: C0, C2, C3, AMC-CNN, seeds 0-2, and ML-DSTA seed 0 (`results_audit/kaggle_confirm_out`); conditions C, D, E, F.
- C, D and F are re-scored as a check that the saved models are the reported ones. If a method's re-scored C, D or F differ from the reported rows, that is reported, and its 2 x 2 uses the four re-scored cells from the same models.

**Analysis (descriptive, per method and dataset; seed-averaged on WISDM-2019).** With C, D, E, F the means over test subjects and T = C - F the total fall:
- overlap effect with familiar distractors C - D, and with unseen distractors E - F;
- distractor effect with overlap C - E, and without overlap D - F;
- interaction (C - D) - (E - F), equal to (C - E) - (D - F);
- distractor share of T in each order: (D - F) / T (overlap removed first, as reported) and (C - E) / T (distractors removed first); and the order-independent share, the mean of the two, ((C - E) + (D - F)) / 2T (the Shapley value of the two factors).
- Reported: the number of method-dataset pairs in which the distractors account for more than half of the fall by each of the three measures, the median of each, and the per-fold sign of the interaction. The paper's sentence is revised to whatever the order-independent share gives, whichever way it comes out.
- Not tested: these are descriptive decompositions of means. The order-independent share is primary for the paper's wording; the two orders are reported beside it.

## Change of inferential basis (2026-11-12, review comment, author's decision "Yes, switch fully")

**Reason (review):** the primary rule (Holm-corrected Wilcoxon-Pratt on subject scores, at least four of five folds) calls differences "firm" that the fold-level analyses call undecided or practically equivalent (for example +0.3 points with P(equivalent) 0.96), and the subject scores are not independent (a subject's score includes its distractors' queries).

**New rule, for every comparison in both versions of the paper:**
- **Inferential basis:** the random-intercept mixed model with fold as the group (t reference with folds - 1 degrees of freedom; Holm over the same family as before) and the Bayesian correlated t-test on fold means (ROPE +-1 point; decision at posterior probability 0.95). A difference is **established** when the mixed-model Holm p < 0.05 and the Bayesian test does not decide practical equivalence; **practically equivalent** when P(equivalent) > 0.95; otherwise **not established**. Table marks ($^{\dagger}$, $^{\ddagger}$) denote established differences only; $\approx$ denotes practical equivalence.
- **Descriptive:** the Holm-corrected Wilcoxon-Pratt test and the fold count are kept and reported (sensitivity tables, text) as "consistent in direction", never as evidence on their own. The word "firm" is no longer used.
- These fold-level analyses were fixed before they were first computed (2026-11-07, "Sensitivity analyses of the primary comparisons"); the change promotes them and makes the paper's claims more conservative. Where no mixed model was computed before (activity-aware comparisons, simplified baselines, ablation, method study), it is computed now with the same code, Holm over the same family, and reported whatever it shows.

**Applied (2026-11-12).** Code: `inference.py` (the rule); `reply_tables.comparisons` gains the mixed model, Bayesian test, Holm and `verdict`/`mark_est` (checked: its mixed Holm p equals `sensitivity_stats.csv` for all 88 comparisons); `reply_actaware.paired` gains the mixed model; marks in `sgrd_analysis.tex`, `top3_tables.py`, `reply_actaware_all.py`, `fusion_tables.py`, `newmodel_tables.py` follow the verdict; `inference_tables.py` regenerates the SGRD-390 and sensitivity tables. What the rule establishes:
- UCI HAR and WISDM, ML-DSTA against the baselines: none of 88 (Wilcoxon: 18 ahead, 10 behind); none equivalent. Same with activity-aware scoring for every method, and with the simplified baselines (none of 88 each). The main-table and simplified-table marks are removed.
- SGRD-390: 24 of 33 established, all ML-DSTA leads (Wilcoxon: 29 and 4). Not established: ML-DSTA over MC-CNN-GRU and AMC-CNN in S-5, over WISNet and Bi-LSTM with K = 1, over WISNet in S-50, and all four baseline leads (mixed Holm p 0.05 to 0.32).
- Leading methods: SGRD-390 single runs, MC-CNN-GRU over AMC-CNN and over ML-DSTA with K = 1 and in S-50; over three seeds, ML-DSTA over both in S-5 and MC-CNN-GRU over both with K = 1; AMC-CNN and MC-CNN-GRU practically equivalent in S-5 (single runs and seeds). UCI HAR and WISDM: none.
- Rule gains against each method's own scoring (mixed model, uncorrected, as before): ML-DSTA in F on both datasets and with K = 5 on UCI HAR; IDNet in F on WISDM; MC-CNN-GRU, WISNet and Hybrid DL with K = 5 on UCI HAR and Hybrid DL on WISDM (8, against 17 by the Wilcoxon rule).
- Ablation: none established; five variants practically equivalent to the reported model in activity recognition. Self-inclusion: only the UCI HAR retraining result (-7.0 points). Method study (development): C1 with K = 5 on UCI HAR (+3.2); C2, C2 + rule, C3, C3 + rule against familiar distractors on WISDM and C3 on UCI HAR (behind); C1 practically equivalent to C0 in four cells.
- Text: every "firm"/"firmly" replaced (long version 67 replacements, short version and supplement rewritten): "consistent(ly)" for the descriptive Wilcoxon rule, "established" and "practically equivalent" for the inferential rule; the statistics sections of both versions define the new rule and say it replaced the Wilcoxon rule in response to a review.

## Own-query identification scores (fixed 2026-11-12, review comment and author's go-ahead "Yes, prepare it", before any code change or run)

**Reason:** a test subject's identification score is the accuracy over all queries of the episodes built around it, its own and its distractors', so subjects of a fold share queries and the subject-level Wilcoxon tests rest on dependent scores. The fold-level analyses avoid this, but the primary rule does not.

**Score.** Own-query accuracy: the same episodes (same per-subject seeds, same enrolment sets, same distractors), with only the test subject's own queries scored (label 0 in `gait_episode` and `cross_episode`; 10 per episode, 1000 per subject). Every scorer is fitted on the enrolment windows only, so a query's prediction does not depend on which other queries are scored. Opt-in conditions in `strict_eval.py`, scored only when named in `--conditions`, so no existing run changes: `F-own`, `H-gait-k1-own` (UCI HAR, WISDM) and `S-5-own`, `S-5-k1-own`, `S-50-own` (SGRD-390).

**Runs (scoring only, no training):** all twelve methods from the reported fold models: UCI HAR and WISDM (`results_audit/baselines`, `results_audit/models`, `mldsta`), SGRD-390 (baselines from `baselines_sgrd` (fold 1), `kaggle_s2` (folds 2, 4), `kaggle_s1` (folds 3, 5); ML-DSTA from `mldsta_sgrd` and `kaggle_s1`). ML-DSTA with `--fixed-score-seed`; its test-time adaptation is not bit-reproducible, so its own-query scores carry the run-to-run noise measured before (about 0.3 points on a fold mean).

**Analysis (once, after all runs).**
1. The primary comparisons repeated with own-query scores in the identification conditions: UCI HAR and WISDM, the 44 comparisons per dataset with B and H-har-k1 unchanged (activity queries all belong to the test subject) and F and H-gait-k1 replaced; SGRD-390, the 33 comparisons. Same rule (Wilcoxon-Pratt, Holm over the same family, at least four of five folds), and the mixed model and Bayesian test.
2. The comparisons among the three leading methods (`top3_pairs.py`) repeated with own-query scores, the three methods kept as chosen before.
3. Reported: for each comparison, whether the firm result is kept, lost or gained, and the change in the mean difference; per method, the own-query mean beside the reported mean. The primary rule of the paper is not changed; the own-query analysis is reported as a sensitivity analysis, whatever it shows.

### Implementation, checks and bundle (2026-11-12; no own-query score read beyond the format checks below)
- Code: `strict_eval.py` gains `named()` (a condition scored only when `--conditions` names it) and `own_queries()`; `run_standard` scores `F-own` and `H-gait-k1-own`, `run_sgrd` scores `S-5-own`, `S-5-k1-own`, `S-50-own`, each from the same per-subject seed as its parent condition. Backup of the previous file in the session scratchpad. Every scorer (ridge, one-class SVMs, ProtoNet, Matching Networks, ML-DSTA in eval mode) predicts each query from the enrolment windows alone, so restricting the queries leaves each prediction unchanged.
- Checks (laptop): with the changed code, F for MC-CNN-GRU, UCI HAR fold 1, reproduces the reported scores exactly (6 of 6); `F-own` and `H-gait-k1-own` give per-subject means that are multiples of 0.001 (10 queries x 100 episodes), as an all-query score (50 queries) would not be. SGRD-390 S-5 for MC-CNN-GRU, fold 1, from `baselines_sgrd`, reproduces all 78 reported subjects exactly.
- SGRD-390 ML-DSTA models: the laptop folder holds copies of the fold models of seeds 352042 and 389042 that differ from those of Kaggle session 2; the reported folds 2 and 4 come from Kaggle session 2 ("Folds 2 and 4 moved to Kaggle"), so the bundle takes those, and the laptop copy only for fold 1 (27042).
- Runner `run_kaggle_own.py` (23 runs: ML-DSTA SGRD-390 one per fold, then UCI HAR/WISDM ML-DSTA, 11 SGRD-390 baselines, 11 UCI HAR/WISDM baselines); it refuses to start if any of the 180 model files is missing and reports model loads and training per run. Bundle `kaggle_own.zip` (714 MB, 224 files; `make_own_bundle.py`; code hash-identical; the anonymised SGRD-390 cache, identical to the laptop's), notebook `own_study.ipynb`, output `own_kaggle_out.zip`. Smoke test: files found, model loaded, nothing trained, stopped at a 0.03 h limit, zip written; its rows were not read and were deleted.
- Timing (laptop, ML-DSTA, SGRD-390 fold 1, 2 episodes per subject): S-5-own about 0.3 s and S-50-own about 2 s per episode. Estimate: about 15 GPU-hours for ML-DSTA on SGRD-390, 21-25 GPU-hours in all, about 11-13 h on T4 x2: one full session and a shorter second one. Not started.

## Comparisons among the leading methods, not only against ML-DSTA (fixed 2026-11-12, review comment, before any of them was computed)

**Reason:** every reported test compares a baseline with ML-DSTA, and differences between baselines were not tested, which in a benchmark reads as a methods paper.

**Design.** In each primary condition, the three methods with the highest mean accuracy (on the reported scores, so the choice of the three is post hoc and is stated as such) are compared in all three pairs:
- SGRD-390, S-5, S-5 with K = 1 and S-50, from the benchmark runs (`sgrd_all.csv`): 9 comparisons, Holm over the 9. Also, for S-5 and S-5 with K = 1, the same pairs on seed-averaged subject means from the seed test (`kaggle_newmodel`), where those three methods have three seeds: 6 comparisons, Holm over the 6.
- UCI HAR and WISDM, the primary conditions B, F, H-har-k1 and H-gait-k1, from the main table's rows (`reply_tables.load_core`): 12 comparisons per dataset, Holm over the 12.
- Tests as everywhere else: Wilcoxon-Pratt on per-subject differences, firm when Holm p < 0.05 and at least four of five folds agree; mixed model (fold random intercept, Holm over the same family); Bayesian correlated t-test on fold means (ROPE +-1); hierarchical bootstrap interval.
- Reported in full, whatever the result. The tables' existing marks (each baseline against ML-DSTA) are kept, and these comparisons are added beside them.

**Script:** `top3_pairs.py`, run once; `results_audit/top3_pairs.csv`.

### Outcome (2026-11-12; run once, after a first attempt stopped on a non-reported model name before computing anything)
- Top three: SGRD-390 ML-DSTA, MC-CNN-GRU and AMC-CNN in all three primary conditions. UCI HAR: B AMC-CNN, ML-DSTA, WISNet; F MC-CNN-GRU, ML-DSTA, AMC-CNN; H-har-k1 ML-DSTA, AMC-CNN, WISNet; H-gait-k1 WISNet, MC-CNN-GRU, AMC-CNN. WISDM: AMC-CNN and MC-CNN-GRU in every condition, with WISNet (B, H-har-k1), Matching Networks (F) or ProtoNet (H-gait-k1).
- **SGRD-390, single runs (Holm over 9).** S-5: all three pairs firm by the primary rule (ML-DSTA over AMC-CNN +1.0 and over MC-CNN-GRU +1.4, AMC-CNN over MC-CNN-GRU +0.3), none significant in the mixed model; Bayesian: AMC-CNN and MC-CNN-GRU practically equivalent (0.96), the two ML-DSTA leads undecided. K = 1: MC-CNN-GRU over AMC-CNN +2.9 and over ML-DSTA +5.5, firm, mixed Holm p 0.002 and 0.043, Bayesian "better"; AMC-CNN over ML-DSTA +2.6, firm, mixed Holm 0.32, undecided. S-50: MC-CNN-GRU over AMC-CNN +3.9 and over ML-DSTA +9.3, firm, mixed Holm 0.004 and 0.041, "better"; AMC-CNN over ML-DSTA +5.3, firm, mixed 0.27, undecided.
- **SGRD-390, three seeds (Holm over 6).** S-5: ML-DSTA over AMC-CNN +1.1 and over MC-CNN-GRU +1.3, firm, mixed Holm 0.037 and 0.031, undecided; AMC-CNN over MC-CNN-GRU +0.1, firm by the Wilcoxon rule (4 of 5 folds), mixed 0.50, practically equivalent (0.97). K = 1: MC-CNN-GRU over AMC-CNN +2.4 and over ML-DSTA +4.2, firm, mixed 0.003 and 0.010, "better"; AMC-CNN over ML-DSTA +1.8, firm, mixed 0.074, undecided.
- **UCI HAR (Holm over 12):** one firm difference, MC-CNN-GRU over AMC-CNN in F (+5.6, 5 of 5 folds), not significant in the mixed model, Bayesian undecided; the other 11 not firm. **WISDM (Holm over 12):** four firm, AMC-CNN over WISNet in B (+3.5) and H-har-k1 (+4.1), MC-CNN-GRU over WISNet in B (+3.1), AMC-CNN over Matching Networks in F (+4.2); none significant in the mixed model, all undecided. AMC-CNN and MC-CNN-GRU are not firmly different in any condition.
- Reading: on UCI HAR and WISDM the leading methods cannot be separated, whichever pair is tested. On SGRD-390, MC-CNN-GRU is the best method with one enrolment window and with 50 identities, against both others, in all three analyses; in five-way identification the three are within 1.4 points, AMC-CNN and MC-CNN-GRU are practically equivalent, and ML-DSTA's lead over both is significant in the mixed model only over three seeds and undecided in the Bayesian test.

### Condition E: outcome (2026-11-12; `e2x2_analysis.py` run once; `results_audit/e2x2_decomp.csv`, `e2x2_reproduction.csv`)
- **Run:** `e2x2_kaggle_out.zip` (one Kaggle session, T4 x2), extracted to `results_audit/kaggle_e2x2_out/`. All 25 runs complete (66 or 51 `_done` rows), every run loaded its 10 fold models, nothing trained, no error, no NaN.
- **Reproduction of C, D, F:** identical to the reported rows for every baseline except IDNet (one-class SVMs; scikit-learn 1.6.1 on Kaggle against 1.7.2 on the laptop) and for ML-DSTA not bit-reproducible, as expected; largest difference 1.9 points on one subject, mean absolute difference of a cell at most 0.01 points. As fixed, every 2 x 2 uses the four re-scored cells.
- **Result: the reported decomposition was order-dependent, and the order-independent share does not support "the familiar identities account for most of the fall".**
  - UCI HAR and WISDM (24 pairs). With unseen distractors, keeping the overlap (E) restores most of the conventional accuracy: E - F is 19.2 to 37.1 points, against C - D = 2.7 to 28.1 with familiar distractors. With overlap, familiar distractors add little: C - E is 1.8 to 21.6, against D - F = 9.6 to 44.6 without overlap. The interaction (C - D) - (E - F) is negative in all 24 pairs (-5.2 to -31.8 points, mean -18.3; interval excludes zero in 20): each advantage alone keeps accuracy high, and identification falls only when both are removed.
  - Distractor share: as reported (overlap removed first) above one half in 20 of 24, median 0.80; in the reverse order in 0 of 24, median 0.25; order-independent (mean of the two) in 13 of 24, median 0.51, interval entirely above one half in 9 and entirely below in 9.
  - WISDM-2019 (5 methods): E is 94.8 to 98.9 against C 99.3 to 99.9; C - E 1.0 to 4.4, E - F 20.0 to 24.3; interaction -14.1 to -18.2 (all intervals exclude zero). Order-independent share 0.41 to 0.47 for all five (median 0.44), interval below one half in 4; the reported order gave 0.76 to 0.87.
- **Paper revised** (2026-11-12, author's decision "Yes, revise"): `table_decomp.tex` and `table_confirm_protocol.tex` regenerated as full 2 x 2 tables with intervals and fold counts by `e2x2_tables.py` (superseding `decomp_table.py`'s one-order Table 5 and `newmodel_tables.py`'s WISDM-2019 table); condition E defined in the testing procedure; the decomposition, abstract, introduction, discussion and conclusion of both versions, the short version's contributions, research question and recommendations (the first now: remove both shortcuts), and the cover letter rewritten to the 2 x 2 result. Added from the analysis: in E accuracy stays nearer C than F for every pair, in D for 20 of 24 (not DeepConvLSTM, SMO-DNN, Matching Networks on UCI HAR, Matching Networks on WISDM); medians C - D 8.8, C - E 10.2, C - F 40.4 points; the interaction is negative in every fold for 18 of 24 pairs and in four of five for the rest, and in all ten folds for every WISDM-2019 method.
- **Consequence for the paper (to be agreed with the author before any edit):** the sentences that attribute most of the inflation to the familiar identities ("mostly because the distractors are new", "in 20 of the 24 pairs more than half", "76% to 87%", the recommendation built on it) are replaced by what the 2 x 2 shows: the two shortcuts are each sufficient on their own, they contribute about equally once the order is removed (median share 0.51; 0.44 on WISDM-2019), and the strict protocol needs both removed. Table 5 and the WISDM-2019 table become the 2 x 2 tables with intervals.

### Uncertainty of the decomposition (fixed 2026-11-12, review comment, before the intervals were computed)
- For each method and dataset (UCI HAR, WISDM; WISDM-2019 likewise, on seed-averaged subject scores), the per-subject differences C - D, D - F and C - F (and, once E is scored, C - E and E - F) get a 95% hierarchical bootstrap interval, folds then subjects, 10,000 resamples, seed 0: the scheme of `sensitivity_stats.boot`. The distractor share gets an interval from the same resamples, as the ratio of the resampled means. Fold consistency: the number of folds whose mean difference is positive, and the number in which the distractors account for more than half of the fall. Subjects with all the cells involved are used.
- Descriptive; no test or correction. The intervals with five folds are likely too narrow, as stated for the sensitivity analyses. Applied to Table 5 now (C - D, D - F) and to the 2 x 2 table when E arrives.

### Bundle and checks (2026-11-12, author's decision "Make a Kaggle bundle"; no E score read)
- Runner `run_kaggle_e2x2.py` (25 runs: `uw_mldsta`, `w19_mldsta`, 11 `uw_<baseline>`, 12 `w19_<method>_s<k>`), conditions C, D, E, F, 100 episodes, `--resume-partial`; ML-DSTA with `--rules separate --pretrain-batch 128 --fixed-score-seed`, loading `mldsta` (UCI HAR, WISDM; hash-identical to the self-inclusion bundle's `models_in`) and `seed0` (WISDM-2019). The runner refuses to start if any of the 250 model files is missing, and reports per run the number of models loaded and whether anything was trained.
- Bundle `kaggle_e2x2.zip` (974 MB, 294 files; built by `make_e2x2_bundle.py`; code hash-identical; UCI HAR, WISDM v1.1 and the WISDM-2019 cache as in earlier bundles), notebook `e2x2_study.ipynb`, output `e2x2_kaggle_out.zip`.
- Reproduction check (laptop, UCI HAR fold 1, condition F only): MC-CNN-GRU from the saved models reproduces the reported scores exactly (6 of 6 subjects); ML-DSTA within 0.33 points on average (largest 0.74), because its test-time adaptation is not bit-reproducible. As fixed above, every 2 x 2 uses the four re-scored cells from the same run.
- Smoke test (laptop): the runner found its model files, loaded all 10 MC-CNN-GRU fold models, trained nothing, and stopped at a 0.03 h limit after 59 of 66 subjects; its rows were not read and were deleted with the test folder. Timing (laptop, one fold, one condition): MC-CNN-GRU 0.7 min, ML-DSTA 4.9 min. Estimate on T4 x2: about 3-4 h (ML-DSTA dominates; the two ML-DSTA runs go first, one per GPU). Not started.

## Activity-stratified non-overlapping sampling (fixed 2026-11-12, review comment, author's decision "Yes, add it to protocol", before any code change or run)

**Reason.** A review asked that episode construction and leakage prevention be made explicit. Checking the code for it (`split_pool`, chrono=True) showed that non-overlapping identification sampling takes each identity's enrolment windows from the first half of its dynamic-activity pool and its queries from the second half, after a one-window gap. The pool is in storage order, which on several datasets is grouped by activity or recording, so the two halves differ in more than time. Measured from the data alone (`scratchpad/halves.py`; no model run, no score read), the share of query-half windows whose activity does not occur in the enrolment half, median over subjects:
- UCI HAR 0% (total-variation distance between the halves' activity mixes 0.03; the halves are the two repetitions of the recording protocol);
- WISDM 48% (range 0-100%; distance 0.80); WISDM-2019 67% (67-100%; 0.67);
- RealWorld 58%; MotionSense 90% (and 90% from a walking trial absent from the enrolment half); HHAR 0%, but 91% from a phone model absent from the enrolment half;
- SGRD-390: not affected (enrolment walks 1-5, query walks 6-10, walking only).
So on WISDM and WISDM-2019, D and F (and H-gait-k1) partly test identification across activities, and the "overlap" component of the 2 x 2 (C - D, E - F) includes that activity shift. Random sampling (A, C, E) draws enrolment and queries from the same pool, so its activity mix is the same in expectation. Activity recognition (A, B) splits each class's pool separately and is not affected.

**Design: stratified non-overlapping sampling.** For each identity in an episode, its dynamic-activity windows are split by activity (the stratum); within each stratum, in storage order (chronological within an activity on UCI HAR, WISDM and WISDM-2019), the first floor(n/2) windows are enrolment candidates and windows from floor(n/2) + 1 on are query candidates (the one-window gap is kept within each stratum, so no query shares samples with an enrolment window at 50% overlap); strata with fewer than 3 windows are dropped. K enrolment windows are drawn without replacement from the union of the enrolment candidates and Q queries from the union of the query candidates, so the two have the same activity mix in expectation. Everything else is as in D and F: identity eligibility (at least 52 dynamic windows), the per-subject episode seed, the distractor draw (first draw of each episode; later draws can differ from D and F because the window draws consume the generator differently), K = 15 and Q = 10, 5-way, 100 episodes.

**Conditions (opt-in in `strict_eval.py`, scored only when named, so no earlier run changes):** `D-strat` (familiar distractors), `F-strat` (unseen distractors), `H-gait-k1-strat` (unseen, K = 1). C and E are re-scored in the same run, so that each 2 x 2 uses four cells from one run, and as a check against the condition-E run.

**Runs (scoring only, no training), the models of the condition-E run:** UCI HAR and WISDM, 5 folds, the twelve methods (`models_uw`, `models_uw_mldsta`); WISDM-2019, 10 folds, C0, C2, C3 and AMC-CNN with seeds 0-2 and ML-DSTA seed 0 (`models_w19`, `models_w19_mldsta`). ML-DSTA with `--fixed-score-seed`. Not run: HHAR, RealWorld and MotionSense, for which only ML-DSTA's fold models were saved (the baselines would need retraining), and SGRD-390 (not affected). The controls that also use the halves split (static postures, Walk, galleries of 3 and 6, verification, XG-within) are not re-scored; this is stated as a limitation.

**Check before the run:** the halves measurement repeated under the stratified split must give 0% of queries from an activity absent from the enrolment candidates, on all three datasets.

**Analysis (once, after all runs; descriptive unless stated).**
1. The 2 x 2 of the condition-E analysis (`e2x2_analysis.py` quantities and intervals: C - D, E - F, C - E, D - F, interaction, order-independent distractor share, fold counts) with D-strat and F-strat in place of D and F, for every method and dataset, reported beside the existing 2 x 2.
2. Per method and dataset, F-strat - F and H-gait-k1-strat - H-gait-k1 (hierarchical bootstrap interval, fold count): the part of the strict-protocol fall due to the activity shift.
3. Sensitivity: the 44 primary comparisons per dataset on UCI HAR and WISDM with F-strat and H-gait-k1-strat replacing F and H-gait-k1 (B and H-har-k1 unchanged), and the leading-method pairs, under the inferential rule (mixed model, Holm over the same family; Bayesian test); reported whatever they show.
4. Fixed now for the paper, whatever the result: the stratified 2 x 2 becomes the primary decomposition on UCI HAR, WISDM and WISDM-2019 (it is the one that isolates the overlap), and the existing 2 x 2 is reported beside it as the time-and-activity split. For the main comparison, F and H-gait-k1 stay primary as fixed earlier, with the stratified conditions reported as a sensitivity analysis; the protocol section of the paper describes both splits and what the measurement above found. Results are reported to the author before any paper edit.

### Implementation, checks, reduction for time and bundle (2026-11-12; no stratified score read)
- Code: `strict_eval.py` gains `strat_halves()` and a `strata` argument of `gait_episode`; `run_standard` scores the opt-in `D-strat`, `F-strat` and `H-gait-k1-strat` with strata = the activity labels, from the subject's episode seed. Backup of the previous file in the session scratchpad.
- Pre-run check (data only, `scratchpad/strat_check.py`): under the stratified split, 0% of query candidates come from an activity absent from the enrolment candidates on UCI HAR, WISDM and WISDM-2019; activity-mix distance at most 0.026; no shared window; every subject with at least 52 dynamic windows has at least 15 enrolment and 10 query candidates. Passed.
- Laptop checks, UCI HAR fold 1: MC-CNN-GRU with the changed code reproduces C and E of the condition-E run exactly (12 of 12 subject rows); all five conditions give 6 rows, no NaN, model loaded, nothing trained. Timing: MC-CNN-GRU under 0.1 min per fold for all conditions; ML-DSTA 8.2 min per fold for one condition.
- **Reduced for time (author: the run must finish within 4 h because of the submission deadline).** At five conditions the run would take about 4-5 h on T4 x2. Changes, made before any stratified score was read: (1) C and E are not re-scored; the 2 x 2 takes them from the condition-E run (the baselines reproduce them exactly; ML-DSTA within its run-to-run noise, mean absolute difference of a cell at most 0.01 points in the earlier reproduction), so the "four cells from one run" rule of the condition-E design is relaxed for ML-DSTA, and this is stated; (2) `H-gait-k1-strat` is not scored, so analysis item 3 uses F-strat with H-gait-k1 unchanged, and item 2 reports F-strat - F only. The runner stops itself at 3.7 h and writes its zip; a run not finished by then is reported as unfinished.
- Runner `run_kaggle_strat.py` (25 runs, as the condition-E run; conditions `D-strat,F-strat`, 100 episodes, `--resume-partial`; the two ML-DSTA runs first, one per GPU), bundle `kaggle_strat.zip` (974 MB; `make_strat_bundle.py`; code hash-identical; 250 model files), notebook `strat_study.ipynb`, Kaggle dataset name `mldsta-strat`, output `strat_kaggle_out.zip`. Smoke test (laptop): models found and loaded, stopped at a 0.02 h limit, zip written; its rows were not read and were deleted.
- Estimate on T4 x2: ML-DSTA 20 folds x 2 conditions, about 5-8 min each, split over two GPUs, plus about 0.5 h of baselines: about 2-3 h. Not started.

## Seed 0 of the SGRD-390 seed test is a retrained run (noted 2026-11-12, review comment)
- Table 7 (benchmark, `sgrd_all.csv`) and Table 8's seed 0 (`kaggle_newmodel/results_audit/nm_sg_<m>_s0.csv`) are different runs with the same training seed; Table 8's caption had called seed 0 "the run of Table 7". Unrounded, per fold (`scratchpad/seed0_vs_bench.py`): in folds 2-5 (benchmark also on Kaggle) the baselines are identical in all 312 subjects and ML-DSTA's fold means within 0.06 points; in fold 1 (benchmark on the laptop) all differ: S-5 ML-DSTA +0.61, MC-CNN-GRU +0.52, AMC-CNN +0.15; K = 1 +2.61, -0.24, +0.21 points. Overall: S-5 97.219 against 97.332 (ML-DSTA), 95.838 against 95.941 (MC-CNN-GRU), 96.172 against 96.202 (AMC-CNN); K = 1 89.476 against 90.003, 95.019 against 94.970, 92.069 against 92.111.
- Corrected: Table 8's caption (`table_sgrd_seeds.tex`, `newmodel_tables.py`) and the seed-test paragraph of both versions now say that seed 0 was retrained and give the fold-1 differences. No analysis changes: the single-run analyses use Table 7, the three-seed analyses the seed test's own seeds 0-2.

### Outcome (2026-11-13; `strat_analysis.py` run once, as fixed; `results_audit/strat_*.csv`, `strat_analysis_out.txt`)
- **Run:** `strat_kaggle_out.zip`, extracted to `results_audit/kaggle_strat_out/`. All 25 runs complete (66 or 51 `_done` rows, two conditions each), every log 10 model loads, nothing trained, no error, no NaN.
- **F-strat - F (the activity shift inside the time-halves split):** UCI HAR -0.5 to 0.0 points for all twelve methods (no interval above zero): the original split was already balanced there. WISDM +13.4 to +22.9 (median 18.1), interval above zero and positive in every fold for all twelve. WISDM-2019 +19.0 to +24.1 (median 21.9), all five. D-strat - D: UCI HAR about 0; WISDM +2.3 to +14.4; WISDM-2019 +2.9 to +6.1.
- **Stratified 2 x 2.** UCI HAR: unchanged within 0.5 points. WISDM: total C - F 15.7 to 31.6 points (was 38.0 to 48.4); overlap with familiar distractors (C - D) 0.4 to 6.9, with unseen (E - F) 7.0 to 13.6; interaction negative for all twelve (-4.8 to -12.0), interval below zero for all twelve; order-independent distractor share 0.50 to 0.83, interval above one half for 11 of 12. UCI HAR + WISDM together: share median 0.62 (was 0.52), above one half in 16 of 23 estimable pairs (14 with interval above, 6 below, all 6 on UCI HAR); interaction negative in 24, interval excludes zero in 19. WISDM-2019: C 99.3 to 99.9, D-strat 99.2 to 99.9, E 94.8 to 98.9, F-strat 93.8 to 98.8: total fall only 1.0 to 5.4 points, overlap effect about zero (C - D -0.0 to 0.1, E - F 0.0 to 1.0), distractor share 0.87 to 0.98.
- **Reading.** The non-overlapping split as first run took support and queries from different halves of each subject's pool; on WISDM and WISDM-2019 these halves hold different activities, so its fall partly measured identification across activities. With the activity mix held equal: on UCI HAR nothing changes; on WISDM the distractors account for most of a smaller fall; on WISDM-2019 the strict protocol costs only 1 to 5 points and almost all of it is the distractors. The paper's statements that the two shortcuts contribute comparable amounts and that the result replicates on WISDM-2019 (with "the overlapping windows matter slightly more") do not hold under the stratified split.
- **Sensitivity (F-strat in place of F).** UCI HAR: unchanged (16 consistent ML-DSTA leads, none established). WISDM: ML-DSTA consistently ahead in 7 and behind in 11 of 44 (was 2 and 10); one comparison established, ML-DSTA ahead of ProtoNet in F-strat (+12.5 points, mixed Holm 0.016, Bayesian decided); MC-CNN-GRU (+6.5), AMC-CNN (+8.0) and WISNet (+2.4) remain consistently ahead of ML-DSTA, not established. Leading pairs in F: UCI HAR as before; WISDM top three AMC-CNN, MC-CNN-GRU, WISNet; 7 of 24 pairs consistent overall, none established.
- **Consequence for the paper (fixed before the run, to be agreed with the author before any edit):** the stratified 2 x 2 becomes the primary decomposition on UCI HAR, WISDM and WISDM-2019, with the time-halves 2 x 2 beside it; the main comparison keeps F as primary with F-strat as a sensitivity analysis; the activity shift found by the split check is reported as a further protocol effect.

## Matched splits become primary (2026-11-13, author's decision after a review comment; recorded before Hs is scored)
- **Decision (author):** the activity-matched conditions Ds, Fs and Hs (the `-strat` conditions) replace D, F and H-gait-k1 as the primary non-overlapping conditions in the main text: the 2 x 2 tables (Table 4: UCI HAR, WISDM; Table 9: WISDM-2019), the main comparison (Table 5), its 44 comparisons per dataset under the inferential rule, the sensitivity tables and the leading-method pairs. This changes the earlier rule ("F and H-gait-k1 stay primary"); it is made after the stratified results were read and is disclosed as such in Section 3.2 of the paper. The time-halves conditions are reported in the Supplementary Materials (Fs - F and Ds - D per method). Analyses that were not re-scored (ablations, seeds, self-inclusion, activity-aware scoring, method study, robustness, controls, HHAR, RealWorld, MotionSense) keep the time-halves split, and the paper says so.
- **Hs run (laptop, GTX 1650):** `H-gait-k1-strat` (unseen distractors, K = 1, activity-matched halves) for the twelve methods on UCI HAR and WISDM, 5 folds, 100 episodes, from the saved fold models of the condition-E run (`kaggle_e2x2/models_uw`, `models_uw_mldsta`), nothing trained; ML-DSTA with `--fixed-score-seed`. Runner `run_laptop_hstrat.py`; output `results_audit/strat_h/st_h_<method>.csv`. Checks: 66 `_done` rows per run, 66 score rows, no NaN, ten model loads per run, no "trained in". Estimate about 1.5 h.
- **Analysis (once, after the run):** `strat_analysis_h.py`: the 44 comparisons per dataset with B, H-har-k1 unchanged, F replaced by Fs and H-gait-k1 by Hs; the same rule, Holm family and tests as `reply_tables.comparisons`; the leading-method pairs as `top3_pairs`; the sensitivity tables regenerated from these scores. Reported whatever they show.

### Hs run and matched main comparison: outcome (2026-11-13; `strat_analysis_h.py` run once; `results_audit/matched_*.csv`, `strat_analysis_h_out.txt`)
- **Run (laptop):** 12 methods, 0.39 h in all; every method 66 subjects, no NaN, 10 model loads, nothing trained.
- **Means (Table 5, matched):** UCI HAR Fs 46.6-68.2 (ML-DSTA 65.7, best MC-CNN-GRU 68.2), Hs 39.1-54.7 (ML-DSTA 52.9, best MC-CNN-GRU 54.7); WISDM Fs 62.2-82.7 (ML-DSTA 74.7, best AMC-CNN 82.7), Hs 42.4-55.8 (ML-DSTA 48.9, best AMC-CNN 55.8).
- **44 comparisons per dataset:** UCI HAR as with the time-halves split: 16 consistent ML-DSTA leads, none behind, none established, Bayesian test decides 3. WISDM: 10 consistent ML-DSTA leads and 8 consistent baseline leads (time-halves: 2 and 10); one difference established, ML-DSTA ahead of ProtoNet in Fs (+12.5 points, mixed Holm 0.016, P(better) 0.999); Bayesian test decides 6. MC-CNN-GRU (Fs -6.5, Hs -5.4) and AMC-CNN (Fs -8.0, Hs -6.9) consistently ahead of ML-DSTA, not established (mixed Holm 0.07 to 1).
- **Leading pairs:** 9 of 24 consistent (time-halves 5), none established, none practically equivalent. WISDM Fs top three: AMC-CNN, MC-CNN-GRU, WISNet (was Matching Networks third).
- **Paper updated (2026-11-13, author's decision "Yes, update them"):** Table 5 with Fs and Hs (one mark: ML-DSTA ahead of ProtoNet in Fs on WISDM); sensitivity tables for UCI HAR and WISDM and the leading-pair table regenerated with `MATCHED_SPLIT=1` (`reply_tables.matched`; SGRD-390 tables unchanged in content); Section 4.2, the two supplement paragraphs on the fold-level analyses and the leading pairs, the discussion and the recommendations revised to these results. Four repeated supplementary tables removed earlier the same day (simplified baselines, selected configuration, inner-loop steps, alpha sweep), their key numbers kept in the text. The long version's own results text after Table 5 still describes the time-halves comparison.

### Activity composition of the four 2 x 2 cells (checked 2026-11-13, review comment; data only, `scratchpad/mix_check.py`)
- **Comment:** C and E (random sampling) are not activity-matched while Ds and Fs are, so C - Ds, E - Fs and the interaction would be confounded by activity composition; suggested re-running C and E with activity-stratified random sampling.
- **Check:** random sampling draws enrolment and queries from the same pool, so its activity mix equals the pool's in expectation. Total-variation distance between the whole pool (C, E) and the matched enrolment and query pools (Ds, Fs): median 0.000-0.004, at most 0.023 (WISDM). Mean distance between the enrolment and query activity mixes of sampled episodes: random 0.23-0.25, matched 0.21-0.25 (sampling noise of 15 and 10 draws), time-halves 0.21 (UCI HAR), 0.80 (WISDM), 0.74 (WISDM-2019).
- **Decision:** no re-run; stratified random sampling would give the same composition. The paper now states (Section 3.2, Table 4 caption) that the four cells share the activity composition, and that removing the overlap also separates enrolment and queries in time (UCI HAR: largely across performances; WISDM, WISDM-2019: the two halves of one recording).

> **Release copy, entries added on 2026-12-24.** The entries below run from 2026-12-13 to 2026-12-23. The log's entries
> dated 2026-11-19 to 2026-12-13 are left out here: they concern separate method-development studies, partly on the same
> datasets, that this paper does not report. One local folder path was removed from the entry for R1-R9; nothing else
> was changed. Two designs below were not carried out as written: the Kaggle version of the cosine-prototype head study
> was replaced by the laptop version of 2026-12-23 (K3), and the repeated subject-grouped cross-validation has only had
> a smoke test, so it has no result; its scripts are not included.

## Dependence sensitivity of the established results (evaluation-protocol paper, short version; fixed 2026-12-13, review point B, author's decision "Both, A and B"; before any code or output)
- **Why (review):** five folds of one dataset are not five independent replications. Training sets overlap (any two of the five share three quarters of their subjects), so fold outcomes are positively correlated. The mixed model (random intercept per fold, t with folds - 1 df) does not correct for this; the Bayesian correlated t-test does, with rho = 1/5 (Nadeau-Bengio). "Established" rests on the mixed model, so it may be anti-conservative.
- **Scope:** every comparison of the families used for claims in the short version: the primary comparisons with MDST-Net (UCI HAR 44 and WISDM 44 on the activity-matched split, `MATCHED_SPLIT=1`; SGRD-390 33), the leading-method pairs (UCI HAR 12, WISDM 12, SGRD-390 single runs 9, SGRD-390 three seeds 6) and the SGRD-390 seed test (4). Per-subject differences and folds are taken from the same builders as the reported analyses (`sensitivity_stats.real_pairs`, `top3_pairs`, `newmodel_analysis.seed_test`), with their test functions replaced by a recorder; nothing is retrained or re-scored.
- **Analyses, each with Holm within the family as reported:**
  1. **Reproduction:** the reported rule (mixed model, REML, t with k - 1 df; established when Holm p < 0.05 and the Bayesian test with rho = 1/5 does not decide practical equivalence). Must reproduce the reported counts; if it does not, stop and report.
  2. **Overlap-corrected fold-level t-test:** t = mean of fold means / sqrt((1/k + rho/(1 - rho)) s^2), k - 1 df, rho = 1/5 (the frequentist counterpart of the Bayesian test). A comparison stays established when this Holm p < 0.05 and the Bayesian test (rho = 1/5) does not decide equivalence.
  3. **Correlation sensitivity of the Bayesian test:** rho = 0, 1/5, 1/3, 1/2; per family, the number of comparisons decided better, worse or equivalent, and the established count when the equivalence condition uses that rho.
  4. **Leave-one-fold-out:** for each fold, drop it and refit the mixed model on the remaining folds (t with k - 2 df), Holm within the family recomputed on the same reduced data; a result is robust when it is established in every leave-out (Bayesian condition with rho = 1/5 on the remaining fold means).
- **Outputs:** `dependence_sensitivity.py`, run once; `results_audit/dependence_sensitivity.csv` (one row per comparison and analysis) and `dependence_sensitivity_out.txt` (counts per family; the established results that fail any analysis). Reported to the author whatever they show, before any change to the paper.
- **Paper (after the author has seen the results):** one supplementary table with the counts per family under each analysis, and one sentence in Section 3.4. No claim is upgraded on the strength of this analysis; a claim that does not survive the corrected test is reported as sensitive to the dependence assumption.

### Dependence sensitivity: outcome (2026-12-13; `dependence_sensitivity.py` run once, 68 s; `results_audit/dependence_sensitivity.csv`, `dependence_sensitivity_out.txt`)
- **Reproduction:** all reported established counts reproduced (UCI HAR 0, WISDM 1, SGRD-390 24; leading pairs 0, 0, 4 single runs, 4 three seeds; seed test 4).
- **Overlap-corrected fold-level t-test (rho = 1/5):** established results that survive: WISDM 0 of 1 (MDST-Net over ProtoNet, Holm 0.074); SGRD-390 primary 11 of 24 (the leads over IDNet in all three conditions, Matching Networks in all three, ProtoNet with K = 1 and in S-50, Hybrid DL in S-5 and with K = 1, Bi-LSTM in S-5); leading pairs, single runs 2 of 4 (MC-CNN-GRU over AMC-CNN with K = 1 and in S-50; not its leads over MDST-Net); three seeds 2 of 4 (MC-CNN-GRU over AMC-CNN and over MDST-Net with K = 1; not MDST-Net's five-way leads); seed test 1 of 4 (MC-CNN-GRU over MDST-Net with K = 1).
- **Leave-one-fold-out (mixed model on four folds, 3 df):** established in every leave-out: SGRD-390 primary 6 of 24 (IDNet in all three conditions, Matching Networks with K = 1 and in S-50, Hybrid DL with K = 1); leading pairs 1 of 4 single runs (MC-CNN-GRU over AMC-CNN in S-50) and 1 of 4 three seeds (MC-CNN-GRU over AMC-CNN with K = 1); seed test 1 of 4 (MC-CNN-GRU over MDST-Net with K = 1); WISDM 0 of 1. With four folds and 3 df the refit has much less power, so a failure here is not evidence that one fold drives a result.
- **Bayesian rho:** decisions fall as rho grows (UCI HAR primary: better 12, 3, 1, 0 at rho 0, 1/5, 1/3, 1/2; SGRD-390 primary 26/3, 25/2, 25/2, 24/0 better/worse); no comparison becomes practically equivalent at rho >= 1/5 except those reported, so the established counts under the reported rule do not change with rho.
- **Reading:** the established results rest on the uncorrected mixed model. With the correction for overlapping training sets, about half of them remain: the larger SGRD-390 leads of MDST-Net, and MC-CNN-GRU's leads over AMC-CNN with one enrolment window and 50 identities. MDST-Net's five-way leads over MC-CNN-GRU and AMC-CNN (over three seeds), its lead over ProtoNet on WISDM, and MC-CNN-GRU's single-run leads over MDST-Net do not survive.

### Dependence sensitivity: paper updated (2026-12-13, author's decision "Yes, go with all your recommendations", after the outcome was read)
- The reported rule (mixed model) stays the inferential basis; the overlap-corrected test is reported as a sensitivity bound. No claim is upgraded.
- Short version: Section 3.4 states the two kinds of dependence and that the mixed model does not correct for overlapping training folds (Nadeau and Bengio 2003 added as a reference); a second mark ($^{\dagger\dagger}$) in the SGRD-390 table (11 cells) and the leading-pairs table (4 cells) for results that remain established with the correction; every claim that does not survive is marked as sensitive (WISDM ProtoNet, seed-test five-way leads, MC-CNN-GRU's single-run leads over MDST-Net); Discussion, Limitations, Conclusions and abstract say so ("11 of 33 primary comparisons survive a correction for overlapping training folds"); "best" replaced by "most accurate on SGRD-390". Supplement: one paragraph and Table S15 (counts per family) at the end of Section S10.

## Training-seed repeats of the principal methods on UCI HAR and WISDM (evaluation-protocol paper, short version; fixed 2026-12-13, review recommendation A, author's decision "Yes, all three"; before any code or run)
- **Why (review):** the UCI HAR and WISDM comparisons rest on one training run per fold, and MDST-Net's fold means vary across seeds by 3.7 to 4.3 points; small differences between methods may be training noise.
- **Methods:** the four principal methods of the UCI HAR and WISDM results: MDST-Net, MC-CNN-GRU, AMC-CNN and WISNet (the methods leading identification on at least one dataset in Table 6). They were named after the results had been read, so this study is exploratory: it tests whether their ordering is stable across training seeds, not which method is best.
- **Seeds:** training seeds 0, 1 and 2 (seed offsets, as in the SGRD-390 seed test); subject folds, validation splits and test episodes fixed, the same for every method and seed. Seed 0 is the reported run of each method (scores already in the paper). Seeds 1 and 2:
  - MDST-Net: the fusion study's `fullseed1`, `fullseed2` models (Kaggle), scored, not retrained (`--fixed-score-seed`, as in the matched run);
  - MC-CNN-GRU: the method study's `mccnngru_s1`, `mccnngru_s2` models (Kaggle), scored, not retrained;
  - AMC-CNN (restored) and WISNet: trained now (Kaggle, 2 x T4), with `--train-seed-offset 1` and `2`, and saved.
  Seeds 1 and 2 come from Kaggle and seed 0 from the laptop; for MC-CNN-GRU the Kaggle retrain of seed 0 reproduced the benchmark within 0.2 to 0.5 points (2.0 in WISDM one-shot identification), and this difference is reported.
- **Conditions:** B, H-har-k1, F-strat and H-gait-k1-strat on UCI HAR and WISDM, 5 folds, 100 episodes per test subject, the activity-matched split as in Table 6.
- **Code:** the evaluation code of the matched run (`kaggle_strat/`, hash-identical copies), not the current top-level code, which has since gained unrelated additions for the other paper.
- **Analysis (`seeds_analysis.py`, written before the outputs are read, run once):**
  1. Per method, condition and dataset: the three seed means, their mean and standard deviation, and the standard deviation across seeds of each fold's mean (averaged over folds).
  2. For each of the six method pairs in each condition and dataset: the difference of the seed-averaged subject means; the number of the nine seed pairings (seed of one method against seed of the other) in which the difference has the same sign as the seed-averaged difference; and, on the seed-averaged subject means, the mixed model and the Bayesian test (rho = 1/5) with Holm over the 24 pairs per dataset, plus the overlap-corrected fold-level t-test. Reported as exploratory.
  3. The ranking of the four methods per seed and condition.
- **Reporting:** the seed means and standard deviations, the direction stability and the exploratory tests in one supplementary table, and one or two sentences in Section 4.2; whatever they show. No result already in the paper is replaced; a difference that changes sign across seeds is reported as not stable.
- **Checks:** the runner stops if a model file that should be loaded is missing; each scoring run must log one model load per fold and no training; each training run must log training and save one model per fold; 66 `_done` rows per run (30 UCI HAR + 36 WISDM subjects); no NaN. Only row counts and these checks are read before the analysis.

### Seed repeats: implementation, checks and bundle (2026-12-13/14; no seed-repeat result read)
- **Bundle:** `make_seeds_bundle.py` -> `kaggle_seeds.zip` (220 MB): the 11 evaluation-code files copied from `kaggle_strat/` (hash-identical), `run_kaggle_seeds.py`, UCI HAR, WISDM v1.1, `higher/`, 20 MDST-Net models (`fullseed1`, `fullseed2`) and 20 MC-CNN-GRU models (`mccnngru_s1`, `mccnngru_s2`). Eight runs: four scoring runs (models loaded) and four training runs (AMC-CNN, WISNet; seeds 1, 2; models saved and restored on resume).
- **Smoke test (laptop, one UCI HAR fold, 5 episodes, only checks read):** MC-CNN-GRU seed 1 and MDST-Net seed 1 each loaded one model and trained nothing; AMC-CNN seed 1 trained and saved one model (512 s); every run wrote 6 `_done` rows and 30 score rows, no NaN, no error.
- **Analysis script written before any output:** `seeds_analysis.py` (sha256 10ea182fb04a09aa...), checked with `--selftest` on made-up seeds (seed 0 plus noise; nothing written). The real run reads `results_audit/seeds_out/results_audit/sd_*.csv` once.
- **Estimate:** about 3.5 to 5 h on Kaggle (GPU T4 x2), mostly the 40 fold trainings; within one session.

### Seed repeats: run, checks and outcome (2026-12-14; analysis run once, unchanged)
- **Run:** Kaggle (GPU T4 x2), `seeds_kaggle_out.zip` returned by the author, extracted to `results_audit/seeds_out/`. Checks (read before the analysis): all 8 runs 66 `_done` rows, 326 rows, no NaN; MDST-Net and MC-CNN-GRU loaded 10 of 10 fold models each and trained nothing; AMC-CNN and WISNet saved 20 of 20 fold models each. `seeds_analysis.py` hash verified (10ea182fb04a09aa...) and run once; outputs `results_audit/seeds_analysis_{means,pairs,ranks}.csv` and `_out.txt`.
- **Seed spread:** SD of the three seed means 0.04 to 1.27 points for the three baselines (median 0.54), 0.48 to 4.94 for MDST-Net (median 1.02); fold-level SD across seeds 0.46 to 2.42 (baselines) and 1.37 to 5.20 (MDST-Net). The largest is MDST-Net in UCI HAR one-shot activity recognition (93.3, 95.1, 85.8).
- **UCI HAR:** identification (F_s) MC-CNN-GRU 68.3, AMC-CNN 64.1, MDST-Net 63.8, WISNet 62.0 (seed means); MC-CNN-GRU first with every seed, the other three change places. One-shot identification (H_s) MC-CNN-GRU first with every seed, MDST-Net last with every seed. In B and one-shot activity recognition the leader changes with the seed. Direction 9 of 9 in 5 of 24 pairs; no pair established (mixed model or corrected); Bayes decides 1 of 24 (MC-CNN-GRU over AMC-CNN in F_s).
- **WISDM:** the same ranking with every seed in all four conditions: AMC-CNN > MC-CNN-GRU > WISNet > MDST-Net (identification 83.2, 81.7, 76.9, 75.8). Direction 9 of 9 in 23 of 24 pairs. Established under the reported rule: 1 of 24 (MC-CNN-GRU over MDST-Net in F_s, -5.9 points, mixed Holm p = 0.041); with the overlap correction 0 of 24.
- **Reading:** the single-run orderings in the paper hold up on WISDM and, for MC-CNN-GRU's lead, on UCI HAR; the order of the other three UCI HAR methods is within seed noise. Consistent with "the strongest methods cannot be separated with the data available": with three seeds one WISDM difference reaches the reported rule and none survives the correction. MDST-Net is the most seed-sensitive method. Exploratory; no paper text changed yet (results reported to the author first).

### Seed repeats: paper updated (2026-12-14, author's decision "Yes, add them", after the outcome was read)
- **Added check:** `seeds_folds.py` applies the dependence check of 2026-12-13 to the one result established in the seed repeats (WISDM F_s, MDST-Net - MC-CNN-GRU): fold differences -7.7, -6.1, -5.4, -6.8, -3.1 (same sign in all five folds); established in 1 of 5 leave-one-fold-out refits (Holm over 24, rho 1/5); with the correction not established (Holm p = 0.18). Run once; `results_audit/seeds_folds.csv`.
- **Short version, supplement:** new paragraphs and Table S15 (seed means and SD, pair differences with direction counts over the nine seed pairings, the established mark) after Table S14 in Section S10; two rows added to Table S16 (UCI HAR 24/0/0/0, WISDM 24/1/0/0, marked as applied after the run) and one to Table S17; a sentence in the dependence paragraph; the reproducibility table lists seeds 1 and 2 as Kaggle runs. Later tables renumbered (S16-S18).
- **Short version, main text:** two sentences in Section 4.2 (WISDM order stable across seeds, one established difference that does not survive the correction; UCI HAR MC-CNN-GRU leads with every seed, MDST-Net's single-run second place within seed variation); Limitations updated (baseline seed SD at most 1.3 points, MDST-Net up to 4.9; seeds 1-2 on Kaggle, seed 0 on the laptop); Table 3 gains the two 13 Dec decisions (dependence check: Sensitivity; seed repeats: Exploratory). Abstract and conclusions unchanged. Main text 25 pages, supplement 26; no undefined references; the only warnings are the three pre-existing 1.5 pt vbox warnings in Table 11.
- The long version (`sensors/sensors.tex`) is not updated.

### Review response: split flexibility, inference scope, scope of claims (2026-12-15; text and descriptive additions only, no new test)
- **Split flexibility:** the abstract now gives the strict-protocol accuracy under both splits (time-halves, as planned: 46.1-68.6%; activity-matched, adopted after the first results: 46.6-82.7%) and calls WISDM-2019 an exploratory replication with both costs (22-26 points time-halves, 1-5 activity-matched). The introduction, Section 4.5, Discussion and Conclusions state both WISDM-2019 costs and that the small effect is exploratory; Section 4.5 no longer says that the dataset determines the protocol effect. The WISDM share of the fall is given under both splits (54% and 70%).
- **Fold ranges:** `fold_ranges.py` (descriptive) gives the smallest and largest fold mean of the difference for all 121 primary comparisons and the 24 UCI HAR/WISDM leading pairs (`results_audit/fold_ranges.csv`); added as a "Fold range" column to Supplementary Tables S11-S14 (all 145 rows matched the tables' means). Median range: UCI HAR 12.4, WISDM 10.8, SGRD-390 7.1 points; the range includes zero in 27/44, 31/44 and 4/33 primary comparisons.
- **Inference scope:** Section 3.4 and the Limitations state that five folds estimate the between-fold variance poorly, that the correlation 1/5 is assumed, that every inference is about these datasets under this cross-validation design, and that a non-established difference is not evidence of equality. "Level with" replaced by "close to" in two places.
- **Scope of claims:** SGRD-390 differences described as subject identification under its recording conditions (one phone, one position, scripted walking), not robustness of gait recognition; the body-position result is given more weight in Section 4.6, the Discussion (subject identification vs gait-based identification vs biometric authentication), the Conclusions and the abstract; Section 3.3 and the Limitations state that the results concern the re-implementations and do not measure how much each original system would lose.
- Main text 26 pages, supplement 27; no undefined references. Backup: `backup_2026-12-15_before_review5`. The long version is not updated.

### Review response, section checklist (2026-12-15; text only)
- Section 3.2: states that the activity-matched split was chosen after results had been read, that the main results are reported under both splits, and that conclusions that change with the split are exploratory.
- Section 4.3, SGRD-390 table and leading-pairs table captions, Discussion: the 24 established vs 11 corrected distinction made explicit (single dagger = established only under the rule that treats folds as independent; double dagger = established under both; 6 in every leave-one-fold-out refit; the 11 are the differences to rely on). Count of single daggers in the SGRD-390 table verified (13).
- Section 4.5: the uncorrected three-fold Wilcoxon p-values are stated to be descriptive, with no difference established and none used for a conclusion about which method is better.
- Abstract, 3.4, 4.6/Discussion, Section 5 and Conclusions already covered by the previous entry.

### Review response: split counterfactual, robust basis, dataset independence (2026-12-15; text only)
- Section 3.6: states that whether the activity-matched split would have replaced the planned one had its results been less favourable cannot be known; the time-halves split is called the pre-specified analysis; the matched split removes a known activity confound but does not settle the WISDM reading; only conclusions that hold under both splits are findings, the rest exploratory. The tables are unchanged (they still use the activity-matched split for D_s/F_s/H_s, with both splits in Table 5); whether to make time-halves primary again throughout is left to the author.
- Section 3.4, Section 4.3 (previous entry), Limitations, Conclusions: claims of established differences rest on the 11 SGRD-390 comparisons that survive the correction; the other 13 are called suggestive; 24 no longer used as a headline.
- Limitations and Section 4.4: the seven datasets are not seven independent tests (sizes, no separation by day, SGRD-390 one phone and one position); WISDM-2019 is an external dataset replication, not an independent participant-level one.
- Section 4.5 and Discussion: RealWorld (15 subjects, three folds) gives strong evidence of a placement problem but not a general estimate of its size.
- Conclusions: the twelve methods are "as implemented here, under a shared framework rather than as faithful reproductions of the published systems".
- **Author's decision (2026-12-15, "Keep tables as they are"):** the tables keep the activity-matched split for D_s/F_s/H_s, with both splits side by side in Table 5; the time-halves split is not re-made primary. The text framing of Section 3.6 stands.

### Review response: wording consistency (2026-12-15; text only, tables unchanged per the author's decision)
- Split: "made primary" removed throughout; the activity-matched split is described as a post hoc analysis used in place of D, F, H in the main tables, beside the pre-specified time-halves split (Section 3.2, Table 3, Table 5 caption, Sections 4.1, 4.4, Discussion, Supplementary Section S8). Abstract calls it "a post hoc split".
- "Cannot be separated" replaced by "no difference ... is established" (abstract, Section 4.2 title, Section 4.1, Discussion, Conclusions, supplement), with "this does not show that they are equivalent" where it matters.
- Gait wording: the controls are said to show a mix of movement pattern, placement, orientation and recording conditions; the representation cannot be shown to be primarily a gait signature.
- Small control datasets: HHAR (9 subjects, three-way) cannot show device-independent identification in general; the abstract and Discussion qualify the phone-model and walking-trial results as coming from small control datasets.
- Rankings: the Discussion states that no method is best overall, citing MDST-Net's seed variation on UCI HAR and WISDM (SD up to 4.9 points against at most 1.3 for the baselines).
- Abstract 200 words; main text 26 pages, supplement 27; no undefined references.

### Review response: evidential hierarchy of the two splits (2026-12-15; text only, tables unchanged per the author's decision)
- Section 4.1 now opens with the pre-specified time-halves results (costs 31.0-45.8 UCI HAR, 38.1-48.4 WISDM; identification 46.1-68.6%), called the primary results; the detailed tables and figures are described as using the post hoc activity-matched split, exploratory wherever the splits differ. The matched decomposition is said to describe that split only; neither decomposition is a definitive explanation.
- Abstract: "46.1-68.6% under the pre-specified split ...; an exploratory, post hoc split within each activity gives 46.6-82.7%"; WISDM-2019 "22-26 points under the pre-specified split and 1-5 under the post hoc one" (192 words).
- Discussion: the fall is 31-48 points under the pre-specified split, 16-46 under the post hoc one. Conclusions: pre-specified range first; the WISDM attribution to familiar identities holds only under the post hoc split.
- Main text 27 pages, supplement 27; no undefined references.

### Review response: statistical claims (2026-12-15; text only)
- Fold-level differences now in the main text: Section 4.2 gives the fold-range summary (median 12.4 and 10.8 points; zero included in 27 and 31 of 44); Section 4.3 states that all 24 established SGRD-390 results point the same way in every fold, with smallest fold difference 4.2 points for the 11 corrected results and 2.0 for the other 13 (from `dependence_folds.csv`).
- SGRD-390 seed test: the five-way leads are "established under the reported rule" and "suggestive rather than robust"; "reproducible in direction across seeds, but small and not robust to the overlap correction".
- Section 3.4: the framework is "a defensible, sensitivity-aware approach under a constrained cross-validation design", not definitive. Discussion recommendation: with 78 subjects per fold "some" differences could be established, fewer than half surviving the correction.
- Abstract and Conclusions already lead with the 11 corrected comparisons. Main text 27 pages, supplement 27; no undefined references.

### Review response: MDST-Net prominence (2026-12-15; text only)
- Introduction: MDST-Net "is therefore not a contribution of this paper but one benchmarked candidate among twelve, with mixed results; the contributions concern the evaluation."
- Section 4.3: one-sentence summary before the MDST-Net comparisons (about one point ahead of the two strongest baselines in five-way identification, not robust; 2.6 to 9.3 points behind them with one enrolment window or 50 identities).
- Conclusions: MDST-Net did not outperform the strongest baselines overall. Abstract unchanged (it does not mention MDST-Net). Main text 27 pages; no undefined references.

### Review response: the common ridge head of the baselines (2026-12-15; text only, no new run)
- Facts checked in the paper's code (`kaggle_strat/protocol.py`, `run_baselines.py`): ridge penalty fixed at 0.5 (MDST-Net's activity-head value), not tuned on validation or test subjects; penultimate-layer embeddings not normalized; all methods scored on the same per-subject-seeded episodes; the nine supervised baselines trained with cross-entropy over training identities; ProtoNet, Matching Networks keep their own heads, IDNet its one-class SVMs.
- Section 3.3: new paragraph justifying the common head, its possible bias (fixed penalty on unnormalized embeddings), and what it permits (conclusions about these embeddings under this head and protocol, not about the original systems). Partial evidence: SGRD-390 cosine verification (EER) orders the eight ridge-scored baselines almost as identification does, Spearman 0.93 (S-5) and 0.98 (S-50), computed from the published table values. Identification under a cosine-prototype head was not run.
- Limitations and Supplementary Section S2 updated accordingly.

## Cosine-prototype head for the supervised baselines (evaluation-protocol paper, short version; fixed 2026-12-15, review question "would the ranking change under a common prototype or cosine head?", author's decision "Yes, plan it"; before any rescored output)
- **Why:** the eight ridge-scored supervised baselines are scored with a closed-form ridge head (lambda 0.5, unnormalized embeddings), which none of them was designed for and which may favour some representations.
- **Methods rescored:** MC-CNN-GRU, WISNet, Hybrid DL, Bi-LSTM, AMC-CNN, CNN-LSTM, DeepConvLSTM, SMO-DNN. IDNet (one-class SVMs), ProtoNet, Matching Networks and MDST-Net keep their own heads and their reported scores.
- **Head:** cosine nearest prototype, already in the code (`protocol.score_episode`, head "proto": cosine similarity to the mean support embedding of each identity or activity). Nothing tuned.
- **Everything else fixed:** the reported fold models (UCI HAR/WISDM `models_uw`, byte-identical to the reported ones; SGRD-390 `models_sg` from the own-query bundle), the paper's code (hash-identical copies of `kaggle_strat/` in `head_study/`), folds, episodes (100 per test subject) and seeds. Wrapper `head_study/head_eval.py` (sha256 4dc6389d51755e74...) routes every head="ridge" call to head="proto"; checked on synthetic data.
- **Conditions:** UCI HAR and WISDM: B, H-har-k1, F-strat, H-gait-k1-strat (primary) and C (conventional, for the protocol cost); SGRD-390: S-5, S-5-k1, S-50 (primary) and S-conv.
- **Analysis (written as a script before the outputs are read, run once):**
  1. Per baseline, condition and dataset: mean accuracy under the cosine head beside the reported ridge mean, and the difference.
  2. Rankings: per condition, Spearman rank correlation between the two heads over the eight baselines and over all twelve methods (the other four unchanged); whether the three most accurate methods, and the most accurate one, change.
  3. The primary comparisons (MDST-Net against each baseline) recomputed with the cosine scores for the eight baselines: the reported rule (mixed model, Holm over the same 44/44/33 families, Bayesian test) and the overlap-corrected test; established counts beside the reported ones (UCI HAR 0, WISDM 1, SGRD-390 24 and 11 corrected), with every change listed.
  4. Protocol cost C - F_s (UCI HAR, WISDM) and S-conv range (SGRD-390) under the cosine head beside the ridge figures.
- **Reporting:** a sensitivity analysis; one supplementary table and one or two sentences in Section 3.3, whatever it shows. No reported result is replaced.
- **Checks:** before the run, ridge scoring of one SGRD-390 fold scored on Kaggle (fold 2, MC-CNN-GRU, 100 episodes) must reproduce the reported subject scores; if it does not, the ridge head is also rescored on the laptop for all eight baselines and the comparison uses the laptop ridge scores. Each run must log one model load per fold and no training; 66 `_done` rows per UCI HAR/WISDM run and 390 per SGRD-390 run; no NaN. Only these checks are read before the analysis.
- **Setup checks done (2026-12-15):** ridge scoring in `head_study/` reproduces the reported UCI HAR fold-1 F-strat scores of MC-CNN-GRU exactly (6 of 6 subjects). Smoke test of the cosine head (only row counts, NaN and timing read; outputs deleted): UCI HAR fold 1, five conditions, 19 s; SGRD-390 fold 1, 2 and 10 episodes, 15 s and 27 s; one model load each, nothing trained, no NaN.
- **Estimate (laptop, GTX 1650):** about 35 min for UCI HAR and WISDM and about 2.5 h for SGRD-390, about 3 h in all; about 6 h if the ridge head must be rescored too. Not started.

### Cosine-prototype head: moved to Kaggle, both heads scored (2026-12-15, author's request "make kaggle bundle to run"; no rescored output read)
- **Amendment before any output:** the study runs on Kaggle (GPU T4 x2) instead of the laptop, and both heads are scored there in the same session (ridge with `strict_eval.py`, cosine with `head_eval.py`), so the comparison never mixes machines. Analysis step 1-4 compare Kaggle ridge with Kaggle cosine; the reported ridge scores are compared with the Kaggle ridge scores only as a reproduction check, reported whatever it shows. The laptop pre-run check of SGRD-390 fold 2 is therefore not needed.
- **Runner** `run_kaggle_head.py` (sha256 dcbb398faae568c5...): 32 runs (8 baselines x 2 datasets groups x 2 heads), SGRD-390 first; refuses to start if any of the 120 model files or the SGRD-390 cache is missing; reports per run the model loads and training epochs; output `head_kaggle_out.zip` (`results_audit/hd_<head>_<sg|uw>_<method>.csv` and logs).
- **Bundle** `kaggle_head.zip` (566.5 MB; `make_head_bundle.py`): 11 code files hash-identical to `kaggle_strat/`, `head_eval.py`, UCI HAR, WISDM v1.1, the anonymised SGRD-390 cache (from the own-query bundle; numbered subjects, no names), `higher/`, 120 model files hash-checked against their sources, notebook `head_study.ipynb`.
- **Smoke test (laptop, only checks read, outputs deleted):** time-limit stop works and writes the zip; `hd_cos_uw_mccnngru` complete in under 3 min: 66 `_done` rows, all 10 models loaded, nothing trained, no NaN, conditions B, C, F-strat, H-gait-k1-strat, H-har-k1.
- **Estimate:** about 2.5 to 4 h on Kaggle T4 x2, within one session. Not started.

### Cosine-prototype head: analysis script fixed (2026-12-15, while the Kaggle run is started by the author; no rescored output exists here)
- `head_analysis.py` (sha256 f8ab83750c50dc2d...), written and self-tested before any output: steps 0-4 of the design. Step 0 checks every file (390 / 66 `_done` rows, no NaN, one method per file) and stops on a failure, then compares the Kaggle ridge scores with the reported ones (per subject, tolerance 0.006 points). Steps 1-4 compare Kaggle ridge with cosine; MDST-Net, IDNet, ProtoNet and Matching Networks enter with their reported scores. Established and overlap-corrected counts are given for the reported scores, the Kaggle ridge scores and the cosine scores.
- Self-test (`--selftest`, writes nothing): with the reported scores standing in for the Kaggle ridge scores and made-up cosine scores (MC-CNN-GRU +4, WISNet -4, noise SD 1), the script reproduces the reported counts (UCI HAR 0, WISDM 1, SGRD-390 24 with 11 corrected), the reported cost range (C - F_s 15.7-46.0; S-conv 92.8-99.9) and recovers the planted shifts. Row counts: SGRD-390 12,168 subject scores (8 x (3 x 390 + 351)), UCI HAR 1,200, WISDM 1,408.
- Run once on the extracted `head_kaggle_out.zip`; results reported to the author before any change to the paper.

### Short version: consistency check and fixes (2026-12-15, author's request "check the short version for consistency", then "Yes, fix them all"; text only, no new analysis)
- Table 4's caption no longer cites Table 6, so tables are cited in numeric order.
- Section 4.3 seed paragraph: the UCI HAR/WISDM MDST-Net seed figures now cite the training-seed repeats (Table S15: seed-mean SD up to 4.9, fold-mean SD 1.4-5.2); the SGRD-390 fold-mean SDs (1.1 in S-5, 2.9 with K = 1, both MDST-Net's) checked against results_audit/newmodel_sgrd_seeds.csv. Limitations: the ablation-study 3.7-4.3 described as the averaged fold SD with the time-halves split (Table S-seeds).
- Seed test, K = 1: AMC-CNN's gap over MDST-Net stated as established over the test's four comparisons but not over the six of Table 9 (p = 0.074).
- "Strongest methods" replaced by "three most accurate methods" (abstract, Section 4.2 title and text, Table 5 discussion, Discussion, Recommendations, Conclusions), since the seed repeats establish MC-CNN-GRU over MDST-Net (fourth) on WISDM.
- Abstract: WISDM-2019 run by "three, with two variants" (C2, C3 are not among the twelve); 197 words.
- Section 4.3 now states the EER-identification Spearman (0.93 S-5, 0.98 S-50) that Section 3.3 cites.
- Table S-shift caption: D and F come from the condition-E re-scoring run; MDST-Net's WISDM F 52.7 vs 52.6 elsewhere (strat_shift.csv vs load_core), test-time adaptation not bit-reproducible.
- Build: 0 undefined references; main text 28 pages, supplement 27; package re-zipped. Backup: backup_2026-12-15_before_consistency_fix.

## Review of 2026-12-16 (nine requested experiments): checks run while triaging, before any design was fixed
Computed from existing results only, in response to the critique, so post hoc and exploratory; nothing in the paper changed.
- RealWorld F pool (cache_realworld.npz; dynamic windows of each subject in index order, halves with a one-window gap): training uses every training subject's windows from all seven positions (position labels not used). In F, the median share of the enrolment pool at a query's own position is 0.13 (about 1/7), and a median 58% of queries come from an activity absent from the enrolment half (walking and part of climbing-up against the rest of climbing-up and climbing-down). F on RealWorld therefore mixes positions and partly crosses activities.
- UCI HAR static postures (C-static, reply_tables.load_core): per-method 95% Student-t intervals over 30 subjects all exclude 20% (lowest: ProtoNet 25.7 [24.4, 27.0]; MDST-Net/ML-DSTA 30.6 [27.4, 33.7]). One-sided t-test of the five fold means against 20%: p = 0.008 to 0.045 uncorrected; none below 0.05 after Holm over the 12 methods (smallest Holm p about 0.10). Fold 4 is near chance for every method (15.5 to 27.8).
- Saved models: UCI HAR/WISDM fold models of all twelve methods exist (kaggle_strat/models_uw, results_audit/models); SGRD-390 fold models exist (kaggle_own/models_sg); HHAR, RealWorld and MotionSense have saved ML-DSTA models only (results_audit/models), not MC-CNN-GRU or ProtoNet.

## Revision experiments R1-R9 (fixed 2026-12-16, author's request "build kaggle bundle for all", before any code or run)
Requested by a review of the Word revision (items 1-9). All are post hoc with respect to the reported results and are labelled so in the paper. Code: `kaggle_rev/` (a copy of `kaggle_strat/`; every addition is opt-in, either a new condition named in --conditions or a new flag, so no reported condition changes; checked by re-scoring reported cells before the bundle is built). Runner `run_kaggle_rev.py`; output `results_audit/rv_<run>.csv`. 100 episodes, seeds and folds as in the reported runs unless stated. ML-DSTA always `--rules separate --pretrain-batch 128 --fixed-score-seed`.

- **R1 Familiarity vs memorisation (UCI HAR, WISDM; 5 folds; the twelve methods retrained).** `--holdout-frac 0.3`: for every training subject and dynamic activity (storage order = time order), the last round(0.3 n) windows form the held-out block and the window before it is a gap; block and gap are excluded from training (and from the training-window normalisation statistics and the baselines' window-level validation split). Identification models only (`--id-only`, extended to the baselines). Block definitions, per (subject, activity): HO = the last round(0.3 n) windows; TR = the round(0.3 n) windows before the gap (trained on). Unseen subjects (target and unseen distractors) use HO. New conditions, 5-way, K = 15, Q = 10, distractors drawn as in C/E:
  - C-tr / D-tr-strat: familiar distractors from their TR blocks (random split / activity-matched halves within the block);
  - C-ho / D-ho-strat: familiar distractors from their HO blocks;
  - E-ho / F-ho-strat: unseen distractors from their HO blocks;
  - CS-ho / CS-ho-strat: closed set: the target is a training subject scored on its HO block, distractors the other training subjects' HO blocks. Fold f's closed-set targets are the first len(test) subjects of its (shuffled) training list, paired in order with its test subjects; rows carry the paired test subject's id and episode seed; the pairing is printed.
  - plus C, E, D-strat, F-strat on the same retrained models (full pools).
  Eligibility in the block conditions: random split needs 25 windows in the pool; matched halves need 15 and 10 (every UCI HAR and WISDM subject qualifies, checked). Read-out: memorisation = C-tr - C-ho (and D-tr-strat - D-ho-strat); familiarity = C-ho - E-ho (and D-ho-strat - F-ho-strat); closed-set gap = CS-ho-strat - F-ho-strat. Mixed model per difference, as Section 3.4; descriptive otherwise.
- **R2 Controls on the activity-matched split (scoring only).** UCI HAR and WISDM, 5 folds, the twelve methods' saved fold models (`models_uw`, `models_uw_mldsta`). New conditions: C-static-strat, C-gal3-strat, C-gal6-strat, V-eer-strat, V-tar1-strat (enrolment from the first and genuine queries from the second activity-matched halves), F-noise-strat, F-drop-strat; with B, C, E, D-strat, F-strat, C-static, C-gal3, C-gal6, V-eer, V-tar1 re-scored in the same session as the reference. XG-within and XG-cross are walking-only within (or across) one group, so already activity-matched, and are not re-scored.
- **R3 Walk -> other with identical enrolment (scoring only; R2's runs).** C-walk-p and C-walk-other-p: one episode stream; each episode draws the identities and the enrolment windows exactly as C-walk (first half of each identity's walking windows, K = 15) and then the queries either from the second half of walking (C-walk-p) or from the other dynamic activities (C-walk-other-p), with a second generator seeded per episode so the enrolment is identical. Distractors must have 52 walking windows and 10 windows of every query set. Per other dynamic activity a: C-walk-q<a>-p (WISDM: jogging, upstairs, downstairs separately).
- **R4 SGRD-390 fold 1 on Kaggle.** The twelve methods retrained on fold 1 (`--folds 1`, 5 subject-folds), conditions S-5, S-5-k1, S-20, S-50, S-conv, S-eer; models saved (`models_sgf1`). Library versions printed and `pip freeze` written to `results_audit/rv_environment.txt`. Read-out: per-method fold-1 change against the laptop run, Tables 7-9 recomputed with Kaggle fold 1, both reported.
- **R5 WISDM-2019 one-factor variants (MC-CNN-GRU, AMC-CNN, ML-DSTA; seed 0; C, E, D, F, D-strat, F-strat).** (a) 5 subject-folds instead of 10; (b) 10 folds, training subjects limited to 23 per fold (`--train-subjects 23`, WISDM's count); (c) 10 folds, accelerometer only: x, y, z and magnitude (`--channels acc4`, WISDM's four channels). Reference: the reported 10-fold runs. (d) not run. Read-out: C - F-strat per variant against the reference and against WISDM.
- **R6 All pairs and tuning budget (no GPU).** Local analysis of existing scores: all 66 pairs per primary condition, mixed model, Holm within condition; each method's parameter count, epochs and configurations tried, from the code. Reported as an additional analysis; the primary families stay as pre-specified.
- **R7 Position- and device-matched F (HHAR, RealWorld, MotionSense; 3 subject-folds as Table 11).** ML-DSTA from its saved models; MC-CNN-GRU and ProtoNet retrained (their models were not saved) and saved (`models_grp`). Conditions B, F, XG-within, XG-cross (reproduction check against the reported runs), F-strat (activity-matched) and F-gstrat (halves within each activity x group: phone model, body position, walking trial).
- **R8 Static postures.** C-static-strat (R2) plus the local tests already logged above.
- **R9 Gravity and orientation (UCI HAR 5 folds; MotionSense 3 folds; MC-CNN-GRU, AMC-CNN, ML-DSTA).** `--channels nograv`: total-acceleration channels removed (6 channels). `--channels gframe`: each window rotated (minimal rotation) so its mean total acceleration points along +z; body acceleration, gyroscope and total acceleration rotated alike, 9 channels; removes device orientation except heading. Conditions B, C, E, D-strat, F-strat. Reference: UCI HAR from R2's re-scoring; MotionSense full-channel MC-CNN-GRU and ML-DSTA from R7, AMC-CNN full-channel trained here (`--channels full`).
- **R1-R9 code checks (2026-12-16, before the bundle):** old and new code on UCI HAR fold 1 from saved models (MC-CNN-GRU, ProtoNet; 14 reported conditions, 5 episodes): 89 of 89 rows identical each. Gravity frame: rotated mean total acceleration along +z (x, y below 1e-7), vector norms kept. Smoke run of 22 runs covering every new code path (fold 1, 2 epochs, 3 episodes): all exit 0, 3,580 rows, no NaN; scoring-only runs loaded their models and trained nothing. One fix before the bundle, to match the R3 design above: walk_pairs had dropped a one-activity query set whenever any distractor lacked it (WISDM jogging was dropped for every fold-1 subject); now a distractor must have Q windows of every query set, and a one-activity set is dropped only when the target lacks it or too few distractors remain. All folds, WISDM: C-walk-p 35, jogging 32, upstairs and downstairs 28 of 36 subjects; UCI HAR 21 (as C-walk). Expected skips: C-static-strat where a WISDM target lacks 15/10 activity-matched static windows.
- **Split:** two notebooks on one dataset (`mldsta-rev`): part 1 = R1, R4, R2/R3/R8, R7 (39 runs, about 20 GPU-hours); part 2 = R5, R9 (24 runs, about 19.5 GPU-hours).
- **R1-R9 run (2026-12-16):** both parts complete on Kaggle (T4 x2; torch 2.11.0+cu130, CUDA 13.0, numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, Python 3.13.16: the versions recorded for SGRD-390 folds 2-5, so R4's condition holds). 63 of 63 runs with all `_done` rows, 43,015 rows, no NaN, no traceback; every scoring-only run loaded all its models and trained nothing. Output extracted to `rev_kaggle_results\`.
- **Analysis fixed before reading any score:** `rev_analysis.py` (SHA-256 begins 098536a3314cf56e), implementing the read-outs above; R0 adds a reproduction check of the re-scored saved models against the reported scores, and R4 first recomputes the reported 24 / 11 as a check.
  - Code fix after the first run stopped in R4 (head_analysis.established loops over all three datasets; R4 passes SGRD-390 only): H.PRIMARY restricted to SGRD-390 inside r4. No read-out changed. SHA-256 now begins 6d9fa644a7d659c2.
- **R1-R9 results (rev_analysis.py, run once after the R4 fix; full output `rev_kaggle_results/analysis/rev_analysis_out.txt`). Post hoc throughout.**
  - R0: the eleven baselines re-scored from their saved models reproduce every reported row (C, E, D-strat, F-strat; within 0.006 points). MDST-Net: C exact; D-strat, E, F-strat differ by up to 1.3 points per subject despite --fixed-score-seed (GPU adaptation not bit-reproducible, as noted for Table S-shift).
  - R1: every block condition is near ceiling (UCI HAR MDST-Net F-ho-strat 95.0 against F-strat 65.8 on full pools), because enrolment and query within one 30% block are close in time. Memorisation (C-tr - C-ho): WISDM median 2.1 points, established 12 of 12; UCI HAR 0.4, 2 of 12. Matched: WISDM 3.6 (8 of 12), UCI HAR -1.1 (3 of 12). Familiarity (C-ho - E-ho): UCI HAR median 2.9 (0 of 12), WISDM 4.0 (1 of 12); matched 2.3 / 3.3 (0 / 1). Closed set (CS-ho-strat - F-ho-strat): 3.5 / 4.8 (0 / 2). C - F-strat on the retrained models: UCI HAR median 38.2 [23.8, 45.7], WISDM 23.1 [14.0, 30.5], 12 of 12 established on both.
  - R2: UCI HAR controls unchanged by the matched split (medians -0.2 to 1.2 points). WISDM: every control higher on the matched split for every method (C-static +36.6, C-gal3 +14.0, C-gal6 +19.3, V-tar1 +14.4, F-noise +17.8, F-drop +4.7 points median; V-eer -8.9).
  - R3: paired walking - other: WISDM 30.1 to 46.3 points, established 12 of 12 (as unpaired); UCI HAR -11.9 to +10.8, 0 of 12 (as unpaired). WISDM jogging - stairs (25 subjects): -17.0 to +1.6, jogging lower for 10 of 12 methods, established for none.
  - R4: fold-1 Kaggle minus laptop within +-3.1 points for ten methods; ProtoNet -4.7 to -10.3, SMO-DNN -0.8 to -3.1; MDST-Net +0.6 to +2.9 (EER -2.9). MDST-Net vs each baseline: 25 of 33 established (reported 24), 12 overlap-corrected (11); the change is S-5-k1 vs Bi-LSTM. Leading pairs: reported 4 established (MC-CNN-GRU over AMC-CNN and over MDST-Net, S-5-k1 and S-50); with Kaggle fold 1, 2 (MC-CNN-GRU over AMC-CNN, both); MC-CNN-GRU over MDST-Net, Holm 0.107 (S-5-k1) and 0.086 (S-50).
  - R5: C - F-strat on WISDM-2019 stays small under each variant: 5 folds 1.3-3.9, 23 training subjects 1.1-5.6, accelerometer-only 1.6-5.9 (reference 1.0-5.4; WISDM 15.7-22.5). None of the three factors moves it toward WISDM.
  - R6: all 66 pairs, Holm over 66: UCI HAR 0 established in every primary condition; WISDM B 0, F 11, H-har-k1 0, H-gait-k1 1; SGRD-390 S-5 35, S-5-k1 43, S-50 51.
  - R7: RealWorld F 31-38, F-strat 29-32, F-gstrat (position- and activity-matched) 36-45; XG-within 76-92 remains 40-51 points above F-gstrat (all 3 folds). Position mixing explains a few points, not the gap. HHAR: F-gstrat +12.2 for MC-CNN-GRU, about 0 for the others; MotionSense +0.8 to +7. MC-CNN-GRU and ProtoNet retrained: means within about 3 points of reply_groups (ProtoNet MotionSense XG-cross +5.6), per-subject up to 16.
  - R8: UCI HAR static: every interval above 20% on both splits (lowest ProtoNet 26.7 [25.4, 28.0] matched); fold-level test none below 0.05 after Holm (0.087-0.125). WISDM: C-static 5 subjects in one fold, C-static-strat 11 subjects in two folds: not testable at fold level.
  - R9: removing gravity channels lowers activity accuracy B on UCI HAR (-5.1 to -11.5; established for AMC-CNN and MDST-Net) and MotionSense (-2.8 to -4.4, none). Identification F-strat on UCI HAR: nograv MDST-Net -7.6 (0 of 5 folds up), AMC-CNN +4.0, MC-CNN-GRU +3.5; gframe MDST-Net -7.9, AMC-CNN +3.0, MC-CNN-GRU +5.7; none established. MotionSense F-strat changes -2.1 to +0.8. The identification cost of removing gravity is MDST-Net's alone and is in direction only.
- **Paper draft from R1-R9 (2026-12-17, author's "Yes, draft them"):** `word_revision/manuscript_r1.tex` (copy of the Word-revision LaTeX; original untouched); every table number generated from the analysis CSVs by a script, not typed. Computations added for the draft, post hoc, after reading R1-R9:
  - Table 7 (now 8) recomputed with Kaggle fold 1 (means and 95% t-intervals over 390 subjects; daggers from rev_r4_established.csv). Five-fold means move by at most 0.6 points except ProtoNet (up to 2.1). The new table equals Table 8's seed 0: MC-CNN-GRU identical, MDST-Net within 0.01 points.
  - Fold counts with Kaggle fold 1: MDST-Net still ahead in at least 4 of 5 folds for 29 of 33 baseline comparisons (25 established); AMC-CNN ahead of MDST-Net in 3 of 5 folds with K = 1 (was consistent); S-20: MC-CNN-GRU ahead in 5, AMC-CNN in 4 of 5.
  - R6 all pairs on SGRD-390 recomputed with Kaggle fold 1 (R6 itself used the laptop fold): 37, 46, 49 of 66 (S-5, S-5-k1, S-50) against 35, 43, 51; gained 5 pairs, lost 2 (S-50 MDST-Net > CNN-LSTM, SMO-DNN > DeepConvLSTM). The draft quotes the Kaggle-fold-1 counts.
  - Correction to the R1 summary above: on UCI HAR the three established matched "memorisation" differences (D-tr-strat - D-ho-strat) are negative (CNN-LSTM -8.3, DeepConvLSTM -16.2, SMO-DNN -8.4: trained-window distractors harder to reject); WISDM's 8 are positive. Random-split UCI HAR: Bi-LSTM +1.1, IDNet +9.2. The single established familiarity difference is Hybrid DL on WISDM (+12.2 random, +12.3 matched); closed set: CNN-LSTM +5.8, Hybrid DL +15.3 (WISDM). The draft states the directions.

### Merged manuscript with R1-R9 (2026-12-17, author's requests "merge into one keeping title of short, author names, mdst-net and best of both" and "Yes, add them"; no new run)
- `merged/manuscript.tex`: short version as base (title, four authors, MDST-Net, time-halves split pre-specified, overlap correction), with the Word revision's clarifications and the R1-R9 results ported from `word_revision/manuscript_r1.tex`. The version before R1-R9 is kept as `merged/manuscript_without_r1.tex`.
- The overlap correction (Nadeau-Bengio corrected t, rho = 1/5, Holm) was recomputed for SGRD-390 with the Kaggle fold 1, from the R1-R9 outputs and `sgrd_all.csv` (folds 2-5), read only: 25 of 33 MDST-Net comparisons established, 12 also with the correction (11 with the laptop fold), 9 in every leave-one-fold-out refit (6 before); the change is MDST-Net over ProtoNet in S-5, now corrected-established. All 25 point the same way in every fold; smallest fold difference 4.2 (corrected) and 2.0 (others), unchanged. Smallest established difference 4.9 points, 5.9 with the correction (4.8 and 5.7 before).
- Leading pairs, single runs, Kaggle fold 1: MC-CNN-GRU over AMC-CNN established with the correction in S-5 K=1 and S-50; MC-CNN-GRU over MDST-Net not established (Holm 0.107, 0.086), as in R4.
- Per-subject SGRD-390 counts with Kaggle fold 1: S-5 MDST-Net higher 333, MC-CNN-GRU 56, 1 tied (330/59/1 before); S-50 MC-CNN-GRU higher for all 390. Spearman EER vs identification over the eight ridge-scored baselines unchanged (0.93, 0.98).
- `merged/fig_per_subject_other.pdf` redrawn from a scratch copy of `reply_figures.py` with the Kaggle fold 1 and the MDST-Net label; the repository script and the submission folder's figure are unchanged.
- Still open: Supplementary Tables S19-S24 (all pairs, laptop vs Kaggle fold 1, WISDM-2019 variants, channel variants, held-out differences, walk per query activity) and the time-halves control columns in S10; the tuning-budget table (TODO comment in Methods); the lockfile is cited but not yet pushed.

### Supplementary tables for R1-R9 in the merged version (2026-12-17, author's request "Build them"; no new run)
- `merged/supplementary.tex` (the version before is `merged/supplementary_without_r1.tex`): new Section "Revision Experiments" with Tables S19 held-out differences, S20 Walk->other by query activity, S21 SGRD-390 fold 1 laptop vs Kaggle, S22 all pairs (counts and established pairs on UCI HAR/WISDM), S23 all pairs on SGRD-390 (matrices), S24 WISDM-2019 one-factor variants, S25 gravity channels; Table S11 (controls with time halves) in the split section. Repro table is now S26. Generated by `rev_supp_tables.py OUTDIR` from `rev_kaggle_results/analysis/*.csv`; nothing typed.
- All-pairs on SGRD-390 recomputed with the Kaggle fold 1 (`rev_r6_all_pairs.csv` used the laptop fold): 37, 46, 49 of 66, as in the draft.
- SGRD-390 rows of Tables S13 (sensitivity), S17 (dependence counts) and S18 (fold differences) recomputed with the Kaggle fold 1 by `rev_sgrd_supp.py OUTDIR` (functions of sensitivity_stats, dependence_sensitivity, sgrd_analysis; results_audit only read): primary 25 established, 12 corrected, 9 LOFO-robust; leading pairs single runs 2 / 2 / 2 (was 4 / 2 / 1); totals 17 of 36 corrected (was 16 of 37). Folds 2-5 of the fold-difference rows are identical to the earlier table. Wilcoxon-consistent leads: MDST-Net 29 (25 Bayes-better); baselines 3 (MC-CNN-GRU K=1 and S-50, AMC-CNN S-50; AMC-CNN K=1 now 3/5 folds), Bayes decides only MC-CNN-GRU S-50 (P(worse) 0.968; K=1 0.946). Fold 2 has the smallest difference for 21 of 25.
- Correction found while checking: MC-CNN-GRU's B drop on MotionSense without gravity is 2.7 points (-2.748), not 2.8; main text fixed.

### Tuning-budget table (R6), merged manuscript (2026-12-17, author's request "make the tuning-budget table"; no new run)
- Main-text Table 3 (`tab:budget`, Section 3.3), replacing the TODO. Sources: training budgets and in-training searches from `kaggle_strat/strict_eval.py` and `run_baselines.py` (50 epochs, at least 25; few-shot 30 x 50 episodes, at least 15; Hybrid DL PSO 6 particles x 3 iterations of 3 epochs plus a conditional GAN of 20 epochs; SMO-DNN population 20, 15 iterations); settings compared from this log (MDST-Net: `tune_mldsta.csv`, 4 training lengths on 2 pilot folds per dataset; 2 selection rules) and the supplement (5 baselines run without and with restored components); parameters counted from the saved fold-1 models (`models_uw`, `models_uw_mldsta`; identification network; MDST-Net 483k / 399k); times from the SGRD-390 fold-1 rerun logs (`rev_kaggle_results/part1/rev_out/results_audit/rv_sg1_*.log`, one Tesla T4): training = time to first scored subject (MDST-Net: its "trained in" line), total = fold done.
- Deviation from the R6 wording: "GPU hours" for the whole study are not reported, since the laptop runs were not timed consistently; the table gives per-fold time on one common GPU instead.
- Derived: MDST-Net scoring (300 min for 78 subjects) is 15 to 38 times that of the baselines (7.9 to 19.4 min).

## 2026-12-17: Review items 10-15, descriptive figures (no new runs, no new tests)
- Item 10: fold-mean range (min, max of the five fold means) for every cell of the main comparison (matched split) and the SGRD-390 table (Kaggle fold 1): rev_fold_cells.py -> results_audit/rev_fold_cells.csv. All means reproduce the tables.
- Item 11: compact ablation (MDST-Net; temporal only, spectral only, concatenation, no consistency loss, no inner loop, supervised loss), time-halves split as scored; difference and SD of the five fold-mean differences: rev_ablation_main.py -> rev_ablation_main.csv. Verdicts unchanged (fusion_study.csv).
- Item 15: identification-network budget of fold 1 from the code and pools (steps, windows processed, adaptation steps) and SGRD-390 fold-1 scoring time per episode from the Kaggle logs: rev_budget_steps.py -> rev_budget_steps.csv, rev_budget_infer.csv. Actual epochs trained are not logged, so steps are given as the range the stopping rules allow. Baseline per-episode times have a resolution of about 3 ms (log times rounded to 0.1 min).
- Found while checking item 13: (a) the nine supervised baselines stop early on a random 20% of the training subjects' windows (P.split_validation on window indices), not on the validation subjects; the validation subjects are used by MDST-Net, ProtoNet and Matching Networks. (b) MDST-Net receives unstandardized windows (instance and layer normalization inside the network); per-channel standardization with training-subject statistics applies to the eleven baselines only. Both to be corrected in the text; neither changes a result.

## 2026-12-17: Review item 17, time-halves H beside Hs (descriptive)
- Supplementary Table S10 (tab:shift) gains H (identification, K = 1, time-halves split) and Hs (activity-matched) for the twelve methods on UCI HAR and WISDM, with Hs - H, a 95% hierarchical bootstrap interval and the folds with a positive difference, computed exactly as the existing F and D columns (strat_analysis.shift / boot).
- H from reply_tables.load_core() without MATCHED_SPLIT; Hs with MATCHED_SPLIT=1 (strat_h runs). Same saved fold models; nothing trained. Script: rev_s10_halves.py, output results_audit/rev_s10_halves.csv.
- No test, no new claim; values reported to the user before the table is changed.

## Time-halves split returns to the centre of the paper (2026-12-18, author's decision after review)
- **Decision (author):** the pre-specified time-halves split is again the primary analysis in the text, abstract and Figure 1 of the protocol paper; the activity-matched split (decision of 2026-11-13) is reported beside it as post hoc and exploratory. Table contents are unchanged (author: "Keep tables as they are"); a supplementary table gives the time-halves 2 x 2 for every method (`rev_halves_2x2.py`, from `results_audit/e2x2_decomp.csv`, no new scoring).
- **SGRD-390:** claims of established differences lead with the 12 comparisons that survive the correction for overlapping training folds; the other 13 are called suggestive.

## Correlation range and fold-level differences (evaluation-protocol paper; fixed 2026-12-20, review point "dependence between folds"; before any code or output)
- **Why (review):** the Bayesian correlated t-test assumes a fold correlation of 1/5, and the mixed model does not model between-fold dependence. The review asks whether each claimed difference survives a range of assumed correlations, and for the five fold differences of each comparison.
- **Scope:** the families of `dependence_sensitivity.py` (primary comparisons with MDST-Net: UCI HAR 44 and WISDM 44, activity-matched split as reported; SGRD-390 33; leading pairs UCI HAR 12, WISDM 12, SGRD-390 single runs 9, three seeds 6; SGRD-390 seed test 4), with SGRD-390 primary and single-run leading pairs on the Kaggle fold 1 as reported (as `rev_sgrd_supp.py`). No retraining or re-scoring.
- **Analyses, Holm within each family as reported, for rho = 0, 0.2, 0.4, 0.6, 0.8:**
  1. Bayesian correlated t-test: decision (better, worse, practically equivalent within +-1 point, undecided at posterior 0.95).
  2. Overlap-corrected fold-level t-test, variance (1/k + rho/(1 - rho)) s^2, k - 1 df, Holm; established at that rho when Holm p < 0.05 and the Bayesian test at that rho does not decide equivalence.
  - Reproduction check first: at rho = 0.2 the established counts under the reported rule and under the corrected test must match the paper (SGRD-390 primary 25 and 12); if not, stop and report.
- **Per claimed difference** (established under the reported rule): whether it stays established with the corrected test at each rho, and the largest rho at which it does.
- **Fold differences:** the five fold-mean differences for every comparison in scope.
- **Outputs:** `rev_rho_range.py`, run once; `results_audit/rev_rho_range.csv` (one row per comparison: rho columns and the five fold differences), `rev_rho_range_out.txt`. Reported to the author whatever they show, before any edit. The reported rule stays the primary analysis under this cross-validation design; no claim is upgraded.

### Correlation range: outcome (2026-12-20; `rev_rho_range.py` run once, 41 s; `results_audit/rev_rho_range.csv`, `rev_rho_range_out.txt`)
- **Reproduction:** OK (UCI HAR 0, WISDM 1 with 0 corrected, SGRD-390 primary 25 with 12 corrected at rho 0.2).
- **Corrected fold-level test, established at rho 0 / 0.2 / 0.4 / 0.6 / 0.8:** SGRD-390 primary 25 / 12 / 6 / 0 / 0; SGRD-390 leading pairs, single runs 2 / 2 / 1 / 0 / 0; three seeds 4 / 2 / 1 / 0 / 0; seed test 4 / 1 / 0 / 0 / 0; WISDM primary 1 / 0 / 0 / 0 / 0; UCI HAR primary and both UCI HAR and WISDM leading-pair families 0 throughout.
- **At rho 0.4 (6 SGRD-390 primary):** MDST-Net over IDNet in S-5, K = 1 and S-50; over Matching Networks with K = 1 and in S-50; over Hybrid DL with K = 1. Leading pairs: MC-CNN-GRU over AMC-CNN with K = 1 (single runs and three seeds).
- **Bayesian decision "better" (posterior of a difference above 1 point > 0.95) at rho 0.8:** SGRD-390 primary 12 of 33 (all leads over IDNet, ProtoNet, Matching Networks, Hybrid DL and Bi-LSTM in S-5 and K = 1 where established, and the same in S-50 for IDNet, ProtoNet, Matching Networks); WISDM MDST-Net over ProtoNet "better" at every rho although its corrected Holm test fails from rho 0.2.
- **Reading:** no claimed difference survives the corrected test at rho 0.6 or above. The 12 SGRD-390 headline comparisons hold up to rho 0.2, 6 of them to 0.4. Every claimed difference has the same sign in all five folds except MDST-Net minus AMC-CNN with K = 1 over three seeds (0.0 in one fold).

## Repeated subject-grouped cross-validation (evaluation-protocol paper; fixed 2026-12-20, review point "repeated subject-grouped CV", author's decision "Add SGRD-390 too"; before any code change or run)
- **Why (review):** every result rests on one five-fold partition of the subjects. Repeating the whole subject-grouped cross-validation with independently drawn partitions tests whether the principal conclusions are an artefact of that partition. Repetitions reuse the same subjects and overlapping training sets, so they assess partition sensitivity only; they are never pooled as independent observations and add no power to any test.
- **Partitions:** `subject_folds` with a partition seed (new flag `--partition-seed`, default 42 = the reported partition, which must give identical rows). Repetition 1 is the reported partition (its scores are reused, not rerun). New: UCI HAR and WISDM repetitions 2-5 with seeds 101, 202, 303, 404; SGRD-390 repetitions 2-3 with seeds 101, 202. Everything else as reported: 5 folds; validation subjects, training seeds and episodes derived from each fold's test subjects by the existing code; 100 episodes; Kaggle T4.
- **Methods and conditions:**
  - UCI HAR and WISDM: MDST-Net, MC-CNN-GRU, AMC-CNN (restored), WISNet; conditions A, B, H-har-k1 (activity), C, D, E, F, H-gait-k1 (time-halves 2 x 2 and K = 1), D-strat, F-strat, H-gait-k1-strat (activity-matched).
  - SGRD-390: MDST-Net, MC-CNN-GRU, AMC-CNN (restored), IDNet (restored), Matching Networks (restored); conditions S-5, S-5-k1, S-50 (the primary conditions).
- **Analysis (`rev_rcv_analysis.py`, written before the results are read; descriptive):**
  1. Per repetition: mean over test subjects per method and condition; the spread of these means between repetitions (range, SD).
  2. Protocol effect (UCI HAR, WISDM; time-halves primary, matched beside it): C - F, C - E, C - D, the interaction and the distractor share per method and repetition. Conclusions checked: (a) the strict protocol costs every method at least 20 points in every repetition; (b) E and D stay closer to C than to F; (c) the interaction is negative; (d) the share is between one third and two thirds under time-halves.
  3. Paired differences between methods (UCI HAR, WISDM: the six pairs of the four methods in B, F, F-strat, H-gait-k1-strat; SGRD-390: MDST-Net against each of the four baselines and MC-CNN-GRU against AMC-CNN, in the three conditions): the mean difference per repetition, the distribution of fold differences over all repetitions (shown, not tested), and the percentage of repetitions with the same sign as repetition 1.
  4. Per repetition, the reported rule (mixed model with fold as random intercept, Holm within the repetition's family of the comparisons in 3, Bayesian rho = 0.2) and the overlap-corrected test, to report whether a difference established in repetition 1 is established in each other repetition. No count is pooled across repetitions.
  5. Descriptive estimate of the between-fold correlation: for each comparison, rho solved from the variance of the repetition means against the within-repetition variance of fold means (Nadeau and Bengio's model); reported as a range over comparisons, beside the assumed 0.2.
- **Estimate (from the Kaggle logs):** SGRD-390, MDST-Net about 3.5 GPU-h per fold in the three conditions (S-50 alone 2.8 h), the four baselines about 0.7 GPU-h per fold together: about 42 GPU-h for 10 folds. UCI HAR and WISDM: about 15-20 GPU-h for 4 methods x 2 datasets x 20 folds. In all about 57-62 GPU-h, about 30 h on T4 x 2: three Kaggle sessions.
- **Checks during the run:** row counts, `_done` rows and NaN only; no score is read before the run is complete.
- **Reporting:** to the author whatever it shows, before any edit. The reported partition stays the primary analysis; no claim is upgraded on the strength of repetitions.
- **Smoke test (2026-12-20, laptop GTX 1650; fold 1, 2 epochs, 3 episodes):** 5 runs (UCI HAR + WISDM MDST-Net and AMC-CNN; SGRD-390 MDST-Net, IDNet, Matching Networks), exit 0, expected `_done` rows, all conditions present, no NaN; test subjects equal to fold 1 of partition 101 and not to the reported fold 1; a restarted run reloaded its own saved model. Only counts were read. The analysis script's fold mapping was corrected to partition each dataset's full subject list (it had used only the subjects present). Bundle: `kaggle_rcv.zip` (44 files, 66 MB).

## Review points 13-17 of 2026-12-23: three checks (evaluation-protocol paper; fixed 2026-12-23, before any code or output)
Requested by a pasted review. All are post hoc (exploratory level of Section 3.6). Reported to the author whatever they show, before any new number enters the paper.

- **K1. SGRD-390, strict on the conventional condition's subjects (scores only, `rev_checks_1223.py`).** S-conv is scored on the 351 test subjects with at least 52 windows (2 x 25 + 2), the strict conditions on all 390. The saved per-subject scores of S-5, S-5-k1, S-20 and S-50 (Kaggle fold 1, folds 2-5 as reported) are averaged over the same 351 subjects for the twelve methods. Read-out: mean per method on 390 and 351, the change, the range over methods in S-5 beside S-conv, and S-conv minus S-5 paired by subject with its five fold means. Descriptive, no test. The restriction applies to targets only; the distractors of the saved strict episodes still come from all of the fold's test subjects.
- **K2. All 66 pairs with the overlap correction (same script).** For every primary condition of UCI HAR, WISDM (both splits) and SGRD-390 (Kaggle fold 1): mixed model with Holm over the 66 pairs of the condition (must reproduce the reported counts: SGRD-390 37, 46, 49; WISDM 12 of 264 and UCI HAR 0 of 264 on the matched split), then the overlap-corrected t (rho 0.2), Holm over the same 66, with the same Bayesian condition. Read-out: counts, and per method the number of others it is better or worse than with the correction.
- **K3. Head study, laptop version of the study fixed 2026-12-15 (no Kaggle output exists here).** Same eight baselines (MC-CNN-GRU, WISNet, Hybrid DL, Bi-LSTM, AMC-CNN, CNN-LSTM, DeepConvLSTM, SMO-DNN), saved fold models, folds, seeds and 100 episodes per test subject. The other four keep their own heads and reported scores. Changes to that design:
  - SGRD-390 fold 1 uses the Kaggle models (`models_sgf1`), as the paper now does.
  - Three heads: ridge with lambda 0.5 (reported), cosine prototype, and ridge with lambda tuned per baseline, dataset, fold and task on the fold's validation subjects, which the supervised baselines use for nothing else. Grid 0.5 x {1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3}. Criterion: mean validation accuracy over the task's strict conditions (activity: B, H-har-k1; identification: F, H-gait-k1; SGRD-390: S-5, S-5-k1, S-50), each validation subject against the other validation subjects, 20 episodes; ties to the value nearest 0.5. The same lambda is used in every condition of the task, matched split included. A choice at the edge of the grid is reported.
  - Conditions: UCI HAR and WISDM B, H-har-k1, C, D, E, F, H-gait-k1, D-strat, F-strat, H-gait-k1-strat; SGRD-390 S-5, S-5-k1, S-50, S-conv.
  - Check: ridge 0.5 must reproduce the reported subject scores (tolerance 0.006 points; counts of larger differences reported).
  - Analysis as steps 1-4 of the 2026-12-15 design, for cosine and tuned ridge against ridge 0.5, with the time-halves split (primary) as well as the matched one.

### K1 and K2: outcome (2026-12-23; `rev_checks_1223.py`, run once per part; `results_audit/rev_sgrd351_{means,cost}.csv`, `rev_allpairs_corr_{sgrd,uw_matched,uw_halves}.csv`)
- **K1:** restricting the strict conditions to the 351 subjects of S-conv changes no method's mean by more than 0.10 points in S-5, 0.16 in S-5-k1, 0.06 in S-20 and 0.04 in S-50, and no ranking. S-5 range over methods 16.7 (390) and 16.6 (351) against 7.2 for S-conv. S-conv minus S-5 on the same 351: 1.8 (MDST-Net) to 14.0 points (IDNet), positive in every fold for every method.
- **K2 reproduction:** OK (SGRD-390 37, 46, 49 of 66; matched split UCI HAR 0 of 264, WISDM 12 of 264).
- **K2 with the overlap correction (criterion met with and without it):** SGRD-390 22, 28, 40 of 66 (S-5, S-5-k1, S-50); WISDM matched 2 of 264 (both in F_s: MC-CNN-GRU and WISNet over ProtoNet); UCI HAR matched 0. With the time-halves split, none of the 264 pairs on either dataset meets the criterion, with or without the correction.

### K3 head study: outcome (2026-12-23; `head_study/head_local.py` 1213a10e349b4467, `head_local_analysis.py` 076ce45a6eb5db97, analysis run once; `results_audit/head_local/`)
- **Reproduction:** ridge 0.5 matches the reported subject scores (largest difference 0.16 points, largest method mean 0.006). Nothing was trained.
- **SGRD-390:** both other heads raise the baselines in S-5 (cosine +0.1 to +4.8, tuned ridge +2.0 to +4.9). MC-CNN-GRU (99.2, both heads) and AMC-CNN (98.3 / 98.2) pass MDST-Net (97.3), which leads under ridge 0.5 (95.9, 96.2). In S-5-k1 and S-50 the order of the leading three does not change. Comparisons meeting the criterion / with the correction: ridge 0.5 25 / 12, cosine 21 / 10, tuned 21 / 10; the two lost with the correction are MDST-Net over Hybrid DL and Bi-LSTM in S-5.
- **UCI HAR, WISDM:** counts unchanged (0 and, matched split, 1). Protocol cost C - F of the eight baselines, time halves: UCI HAR 31.0-45.8 (ridge 0.5), 28.8-44.4 (cosine), 29.3-44.2 (tuned); WISDM 38.6-48.4, 40.6-49.3, 36.9-49.1. Median distractor share of the eight: UCI HAR 41, 58, 48%; WISDM 56, 68, 60%. Interaction negative in every fold for 13 of 16 pairs under each head.
- **Rankings:** Spearman over the eight baselines, ridge 0.5 against cosine 0.79 to 1.00, against tuned 0.83 to 1.00; in the strict conditions 0.86 to 1.00 and 0.93 to 1.00 (time halves). In UCI HAR F, WISNet and AMC-CNN swap third place.
- **Lambda:** on SGRD-390 5 to 500 in every fold, above the reported 0.5. On UCI HAR and WISDM the choice varies from fold to fold (4 to 5 validation subjects). 33 of 200 choices lie at the edge of the grid (30 high, 3 low).

### Author's decision (2026-12-23): "Add all three"
- K1, K2 and K3 enter the paper as exploratory results. The 66-pair analysis becomes the main comparison of the methods; the decision was made after its results had been read. The planned MDST-Net families are kept as fixed.
- Two descriptive extras for K2, computed after the outcome (`rev_pairs_extra.py`): the 66-pair counts on SGRD-390 at rho 0.4 and 0.6, and under the cosine and tuned heads. Reported to the author first.
- Outcome of the extras (SGRD-390 S-5, S-5-k1, S-50; criterion and correction): rho 0.2 22, 28, 40; rho 0.4 13, 22, 28; rho 0.6 2, 2, 21. At rho 0.2 with the cosine head 31, 29, 44; with the tuned penalty 33, 27, 39. Under both other heads MC-CNN-GRU over AMC-CNN also holds in S-50. Added to the paper on 2026-12-23 at the author's decision (Supplementary Table S26).
