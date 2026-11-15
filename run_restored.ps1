# Part A of "Fair baselines" (evaluation_protocol.md): the five restored baselines, 5 folds, 100 episodes, the
# reply run's conditions. strict_eval.py skips finished folds, so after a crash (a CUDA "unknown error" was seen
# once in the smoke run) this simply starts it again, up to four times, until every test subject is marked done.
#
#   powershell -ExecutionPolicy Bypass -File run_restored.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$out = "results_audit\restored_full.csv"
$conds = "A,B,B-drop,B-noise,C,C-gal3,C-gal6,C-static,C-walk,C-walk-other,D,F,F-drop,F-noise,H-gait-k1,H-har-k1,V-eer,V-tar1"
$want = 5 * (30 + 36)      # _done rows: 5 methods x every test subject of UCI HAR and WISDM
for ($try = 1; $try -le 4; $try++) {
    "$(Get-Date -Format 'HH:mm:ss') attempt $try" | Add-Content results_audit\restored_full.log
    python strict_eval.py --methods amccnn_full,smodnn_full,hdl_full,idnet_full,matching_full --datasets uci,wisdm `
        --subject-folds 5 --max-folds 5 --episodes 100 --conditions $conds --save-baselines results_audit\baselines `
        --out $out *>> results_audit\restored_full.log
    $done = [int](python -c "import pandas as pd; d = pd.read_csv(r'$out'); print((d.condition == '_done').sum())")
    "$(Get-Date -Format 'HH:mm:ss') attempt $try ended: $done of $want subjects done" | Add-Content results_audit\restored_full.log
    if ($done -ge $want) { break }
}
