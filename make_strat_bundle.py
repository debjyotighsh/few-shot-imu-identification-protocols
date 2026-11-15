"""Assembles kaggle_strat/ and kaggle_strat.zip for run_kaggle_strat.py: the evaluation code (hash-identical), the data
of earlier bundles, and exactly the saved fold models the runs need.

    python make_strat_bundle.py
"""
import hashlib
import json
import os
import shutil
import zipfile

import run_kaggle_strat as RK

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "kaggle_strat")
CODE = ["augment.py", "data.py", "fewshot.py", "mada.py", "mldsta_paper.py", "models.py", "protocol.py", "pso.py",
        "run_baselines.py", "smo.py", "strict_eval.py", "run_kaggle_strat.py"]
MODEL_SRC = {"models_uw": os.path.join(HERE, "results_audit", "baselines"),
             "models_uw_mldsta": os.path.join(HERE, "results_audit", "models"),
             "models_w19": os.path.join(HERE, "results_audit", "kaggle_confirm_out", "results_audit", "cf_models"),
             "models_w19_mldsta": os.path.join(HERE, "results_audit", "kaggle_confirm_out", "results_audit", "cf_mldsta")}
NOTEBOOK = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# Activity-stratified non-overlapping sampling\n", "\n",
        "Settings: **Accelerator = GPU T4 x2**, internet not needed.\n",
        "Input: the private dataset `mldsta-strat` only. Then **Save Version → Save & Run All (Commit)**.\n",
        "Scoring only, from saved models; nothing is trained. If the session stops early, add this notebook's\n",
        "previous output as a second input and commit again: finished subjects are kept."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import os, subprocess, sys\n",
        "found = [os.path.join(r, 'run_kaggle_strat.py') for r, _, fs in os.walk('/kaggle/input', followlinks=True)\n",
        "         if 'run_kaggle_strat.py' in fs]\n",
        "dataset = [f for f in found if '/datasets/' in f]      # not the copy inside an earlier session's output\n",
        "found = dataset if len(dataset) == 1 else found\n",
        "if len(found) != 1:\n",
        "    for r, ds, fs in os.walk('/kaggle/input', followlinks=True):\n",
        "        print(r, '|', len(ds), 'dirs |', fs[:5])\n",
        "    raise SystemExit('expected one run_kaggle_strat.py, found %d: %s' % (len(found), found))\n",
        "print('runner:', found[0])\n",
        "subprocess.run(['nvidia-smi'])\n",
        "subprocess.run([sys.executable, found[0]], check=True)"]}],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5}
README = """# Activity-stratified non-overlapping sampling, on Kaggle

Scores conditions D-strat and F-strat (familiar or unseen distractors, non-overlapping with the same activity mix in
enrolment and queries) from the saved fold models of the paper, without
training (evaluation_protocol.md, "Activity-stratified non-overlapping sampling").

- UCI HAR and WISDM, 5 folds: ML-DSTA and the eleven baselines (12 runs).
- WISDM-2019, 10 folds: ML-DSTA seed 0; MC-CNN-GRU, C2, C3 and AMC-CNN with training seeds 0-2 (13 runs).

**Contents:** the evaluation code (hash-identical to the laptop's), UCI HAR, WISDM v1.1, the WISDM-2019 cache,
`higher/` (0.2.1, Apache-2.0), the saved fold models (`models_uw/`, `models_uw_mldsta/`, `models_w19/`,
`models_w19_mldsta/`), `run_kaggle_strat.py` and `strat_study.ipynb`.

**Checks built in:** the runner stops before anything runs if a model file is missing (strict_eval.py would otherwise
train a new model), and after each run it prints how many models were loaded and whether anything was trained.

**Output:** `/kaggle/working/strat_kaggle_out.zip` with `results_audit/st_<run>.csv` and logs. A run is complete at
66 (UCI HAR + WISDM) or 51 (WISDM-2019) `_done` rows. Settings: GPU T4 x2; the runner stops itself at 3.7 h.
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(DST):
        raise SystemExit("%s exists; remove it first" % DST)
    os.makedirs(os.path.join(DST, "results_audit"))
    for f in CODE:
        shutil.copy2(os.path.join(HERE, f), DST)
        assert sha(os.path.join(HERE, f)) == sha(os.path.join(DST, f))
    shutil.copytree(os.path.join(HERE, "kaggle_confirm", "higher"), os.path.join(DST, "higher"))
    for d in ("UCI HAR Dataset", "Wisdm"):
        shutil.copytree(os.path.join(HERE, "kaggle_newmodel", d), os.path.join(DST, d))
    shutil.copy2(os.path.join(HERE, "kaggle_confirm", "results_audit", "cache_wisdm19.npz"),
                 os.path.join(DST, "results_audit"))
    n = 0
    for r in RK.RUNS:
        for rel in r[3]:
            folder, name = rel.split("/")
            os.makedirs(os.path.join(DST, folder), exist_ok=True)
            shutil.copy2(os.path.join(MODEL_SRC[folder], name), os.path.join(DST, folder, name))
            n += 1
    with open(os.path.join(DST, "strat_study.ipynb"), "w", encoding="utf-8") as f:
        json.dump(NOTEBOOK, f, indent=1)
    with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    zpath = DST + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(DST):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, DST))
    print("copied %d model files; %d code files hash-identical" % (n, len(CODE)))
    print("wrote %s (%.1f MB)" % (zpath, os.path.getsize(zpath) / 2 ** 20))


if __name__ == "__main__":
    main()
