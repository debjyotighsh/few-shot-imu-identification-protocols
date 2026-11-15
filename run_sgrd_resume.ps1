# Resumes the laptop half of the SGRD-390 run (run_sgrd.ps1, run_sgrd_b.ps1) after the pause of 2026-11-07 04:33
# (evaluation_protocol.md, "Pause on the laptop"). Part a finishes folds 1-2 in sgrd.csv, part b fold 4 in sgrd_b.csv;
# folds 3 and 5 run on Kaggle. Same command as before plus --folds and --resume-partial: rows already written are
# kept, the saved ML-DSTA model of the fold is loaded, and only the missing (subject, condition) pairs are scored.
# Start both, each in its own window:
#
#   powershell -ExecutionPolicy Bypass -File run_sgrd_resume.ps1 -Part a
#   powershell -ExecutionPolicy Bypass -File run_sgrd_resume.ps1 -Part b
param([ValidateSet("a", "b")][string]$Part = "a")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
if ($Part -eq "a") { $out = "results_audit\sgrd.csv"; $log = "results_audit\sgrd.log"; $folds = "1,2"; $want = 12 * 156 }
else { $out = "results_audit\sgrd_b.csv"; $log = "results_audit\sgrd_b.log"; $folds = "4"; $want = 12 * 78 }
$methods = "mldsta,mccnngru,wisnet,hdl_full,blstm,amccnn_full,cnnlstm,deepconvlstm,idnet_full,smodnn_full,protonet,matching_full"
for ($try = 1; $try -le 4; $try++) {
    "$(Get-Date -Format 'HH:mm:ss') resume attempt $try" | Add-Content $log
    python strict_eval.py --datasets sgrd --methods $methods --subject-folds 5 --max-folds 5 --folds $folds --episodes 100 `
        --rules separate --conditions S-5,S-5-k1,S-20,S-50,S-conv,S-eer --save-baselines results_audit\baselines_sgrd `
        --save-dir results_audit\mldsta_sgrd --resume-partial --out $out *>> $log
    $done = [int](python -c "import pandas as pd; d = pd.read_csv(r'$out'); print((d.condition == '_done').sum())")
    "$(Get-Date -Format 'HH:mm:ss') resume attempt $try ended: $done of $want subjects done" | Add-Content $log
    if ($done -ge $want) { break }
}
