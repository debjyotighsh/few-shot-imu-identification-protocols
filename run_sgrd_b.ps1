# Folds 4 and 5 of the SGRD-390 run (run_sgrd.ps1), in a second process alongside it, writing to its own file.
# Each fold is seeded from its own test subjects, so a fold scores the same here as in run_sgrd.ps1.
# The run_sgrd.ps1 process is stopped once folds 1-3 are done, and the two files are merged on _done rows.
#
#   powershell -ExecutionPolicy Bypass -File run_sgrd_b.ps1
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$out = "results_audit\sgrd_b.csv"
$methods = "mldsta,mccnngru,wisnet,hdl_full,blstm,amccnn_full,cnnlstm,deepconvlstm,idnet_full,smodnn_full,protonet,matching_full"
$want = 12 * 156      # _done rows: 12 methods x the 78 + 78 test subjects of folds 4 and 5
for ($try = 1; $try -le 4; $try++) {
    "$(Get-Date -Format 'HH:mm:ss') attempt $try" | Add-Content results_audit\sgrd_b.log
    python strict_eval.py --datasets sgrd --methods $methods --subject-folds 5 --max-folds 5 --folds 4,5 --episodes 100 `
        --rules separate --conditions S-5,S-5-k1,S-20,S-50,S-conv,S-eer --save-baselines results_audit\baselines_sgrd `
        --save-dir results_audit\mldsta_sgrd --out $out *>> results_audit\sgrd_b.log
    $done = [int](python -c "import pandas as pd; d = pd.read_csv(r'$out'); print((d.condition == '_done').sum())")
    "$(Get-Date -Format 'HH:mm:ss') attempt $try ended: $done of $want subjects done" | Add-Content results_audit\sgrd_b.log
    if ($done -ge $want) { break }
}
