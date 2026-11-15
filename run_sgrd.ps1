# SGRD-390 gait identification (evaluation_protocol.md, "SGRD-390", fixed 2026-11-06): ML-DSTA and the eleven
# baselines of the main table, restored versions, 5 subject folds, 100 episodes, the six S conditions.
# strict_eval.py skips finished folds, so after a crash this starts it again, up to four times.
#
#   powershell -ExecutionPolicy Bypass -File run_sgrd.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$out = "results_audit\sgrd.csv"
$methods = "mldsta,mccnngru,wisnet,hdl_full,blstm,amccnn_full,cnnlstm,deepconvlstm,idnet_full,smodnn_full,protonet,matching_full"
$want = 12 * 390      # _done rows: 12 methods x every test subject
for ($try = 1; $try -le 4; $try++) {
    "$(Get-Date -Format 'HH:mm:ss') attempt $try" | Add-Content results_audit\sgrd.log
    python strict_eval.py --datasets sgrd --methods $methods --subject-folds 5 --max-folds 5 --episodes 100 `
        --rules separate --conditions S-5,S-5-k1,S-20,S-50,S-conv,S-eer --save-baselines results_audit\baselines_sgrd `
        --save-dir results_audit\mldsta_sgrd --out $out *>> results_audit\sgrd.log
    $done = [int](python -c "import pandas as pd; d = pd.read_csv(r'$out'); print((d.condition == '_done').sum())")
    "$(Get-Date -Format 'HH:mm:ss') attempt $try ended: $done of $want subjects done" | Add-Content results_audit\sgrd.log
    if ($done -ge $want) { break }
}
