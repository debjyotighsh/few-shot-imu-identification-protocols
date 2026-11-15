# Self-inclusion check (evaluation_protocol.md, "Self-inclusion check: leave-one-out prototypes in the inner loop").
# Three runs, one after another, on UCI HAR and WISDM, 5 folds, condition F, 100 episodes per test subject.
# Resumable: run again after an interruption; finished subjects are skipped.
Set-Location $PSScriptRoot
$common = @("strict_eval.py", "--datasets", "uci,wisdm", "--methods", "mldsta", "--subject-folds", "5", "--max-folds", "5",
            "--episodes", "100", "--rules", "separate", "--conditions", "F", "--pretrain-batch", "128",
            "--resume-partial", "--adapt-grid", "0.01;5")

# 1. looT: the reported fold models, adapted with the leave-one-out support loss
python @common --load-from mldsta --save-dir results_audit\models --loo-inner --tag looT `
    --out results_audit\loo_looT.csv *>> results_audit\loo_looT.log
"looT exit $LASTEXITCODE"

# 2. looR: the identification encoder meta-trained with the leave-one-out inner loop, scored with it
python @common --id-only --loo-inner --log-training --save-dir results_audit\loo_models --tag looR `
    --out results_audit\loo_looR.csv *>> results_audit\loo_looR.log
"looR exit $LASTEXITCODE"

# 3. looRstd (descriptive): the looR models scored with the standard adaptation
python @common --load-from looR --save-dir results_audit\loo_models --tag looRstd `
    --out results_audit\loo_looRstd.csv *>> results_audit\loo_looRstd.log
"looRstd exit $LASTEXITCODE"
