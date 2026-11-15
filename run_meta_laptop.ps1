# Meta-learning study, the laptop's share (evaluation_protocol.md, "Meta-learning study"): the adaptation grid on
# the no-inner-loop fold models of the fusion study. The same command as run_kaggle_meta.py's steps0 run, with the
# models read from where the fusion study's output was unpacked. Resumable: run again after an interruption.
Set-Location $PSScriptRoot
python strict_eval.py --datasets uci,wisdm --methods mldsta --subject-folds 5 --max-folds 5 --episodes 100 `
    --val-episodes 50 --rules separate --conditions F --pretrain-batch 128 --log-training --resume-partial `
    --load-from steps0 --save-dir results_audit\kaggle_fusion_s1\results_audit\fusion_models `
    --score-val --adapt-grid "0.003,0.01,0.03;0,1,5,10,20" --tag steps0 --out results_audit\meta_steps0.csv `
    *>> results_audit\meta_steps0.log
"exit $LASTEXITCODE"
