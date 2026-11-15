# Part B of "Fair baselines" (evaluation_protocol.md): the activity-aware rule for every baseline, 5 folds, 100
# episodes. The five baselines restored in Part A are rescored from their saved models; the other six were trained
# before models were saved, so they are trained again with the same code and seeds, and saved. strict_eval.py skips
# finished folds, so after a crash this starts it again, up to four times.
#
#   powershell -ExecutionPolicy Bypass -File run_actaware.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$out = "results_audit\actaware_all.csv"
$methods = "amccnn_full,smodnn_full,hdl_full,idnet_full,matching_full,mccnngru,wisnet,blstm,cnnlstm,deepconvlstm,protonet"
$want = 11 * (30 + 36)      # _done rows: 11 baselines x every test subject of UCI HAR and WISDM
for ($try = 1; $try -le 4; $try++) {
    "$(Get-Date -Format 'HH:mm:ss') attempt $try" | Add-Content results_audit\actaware_all.log
    python strict_eval.py --methods $methods --datasets uci,wisdm --subject-folds 5 --max-folds 5 --episodes 100 `
        --conditions D,F,H-gait-k1,H-gait-k5 --act-aware 0,0.25,0.5,0.75,1 --load-baselines results_audit\baselines `
        --save-baselines results_audit\baselines --out $out *>> results_audit\actaware_all.log
    $done = [int](python -c "import pandas as pd; d = pd.read_csv(r'$out'); print((d.condition == '_done').sum())")
    "$(Get-Date -Format 'HH:mm:ss') attempt $try ended: $done of $want subjects done" | Add-Content results_audit\actaware_all.log
    if ($done -ge $want) { break }
}
