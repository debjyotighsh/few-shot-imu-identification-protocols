"""Assembles kaggle_seeds/ and kaggle_seeds.zip for run_kaggle_seeds.py: the matched run's evaluation code
(kaggle_strat/, hash-identical copies), UCI HAR and WISDM v1.1, and exactly the saved models the scoring runs need.

    python make_seeds_bundle.py
"""
import hashlib
import json
import os
import shutil
import zipfile

import run_kaggle_seeds as RK

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "kaggle_seeds")
SNAP = os.path.join(HERE, "kaggle_strat")      # the code of the matched run (evaluation_protocol.md, 2026-12-13)
CODE = ["augment.py", "data.py", "fewshot.py", "mada.py", "mldsta_paper.py", "models.py", "protocol.py", "pso.py",
        "run_baselines.py", "smo.py", "strict_eval.py"]
MODEL_SRC = {"models_mldsta": os.path.join(HERE, "results_audit", "kaggle_fusion_s1", "results_audit", "fusion_models"),
             "models_mcc": os.path.join(HERE, "results_audit", "kaggle_newmodel", "results_audit", "nm_models")}
NOTEBOOK = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# Training-seed repeats of the principal methods\n", "\n",
        "Settings: **Accelerator = GPU T4 x2**, internet not needed.\n",
        "Input: the private dataset `mldsta-seeds` only. Then **Save Version → Save & Run All (Commit)**.\n",
        "AMC-CNN and WISNet are trained (seeds 1, 2); MDST-Net and MC-CNN-GRU are scored from saved models. If the\n",
        "session stops early, add this notebook's previous output as a second input and commit again: finished\n",
        "subjects and saved models are kept."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import os, subprocess, sys\n",
        "found = [os.path.join(r, 'run_kaggle_seeds.py') for r, _, fs in os.walk('/kaggle/input', followlinks=True)\n",
        "         if 'run_kaggle_seeds.py' in fs]\n",
        "dataset = [f for f in found if '/datasets/' in f]      # not the copy inside an earlier session's output\n",
        "found = dataset if len(dataset) == 1 else found\n",
        "if len(found) != 1:\n",
        "    for r, ds, fs in os.walk('/kaggle/input', followlinks=True):\n",
        "        print(r, '|', len(ds), 'dirs |', fs[:5])\n",
        "    raise SystemExit('expected one run_kaggle_seeds.py, found %d: %s' % (len(found), found))\n",
        "print('runner:', found[0])\n",
        "subprocess.run(['nvidia-smi'])\n",
        "subprocess.run([sys.executable, found[0]], check=True)"]}],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5}
README = """# Training-seed repeats of the principal methods, on Kaggle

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
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(DST):
        raise SystemExit("%s exists; remove it first" % DST)
    os.makedirs(os.path.join(DST, "results_audit"))
    for f in CODE:
        shutil.copy2(os.path.join(SNAP, f), DST)
        assert sha(os.path.join(SNAP, f)) == sha(os.path.join(DST, f))
    shutil.copy2(os.path.join(HERE, "run_kaggle_seeds.py"), DST)
    shutil.copytree(os.path.join(HERE, "kaggle_confirm", "higher"), os.path.join(DST, "higher"))
    for d in ("UCI HAR Dataset", "Wisdm"):
        shutil.copytree(os.path.join(HERE, "kaggle_newmodel", d), os.path.join(DST, d))
    n = 0
    for r in RK.RUNS:
        for rel in r[3]:
            folder, name = rel.split("/")
            os.makedirs(os.path.join(DST, folder), exist_ok=True)
            shutil.copy2(os.path.join(MODEL_SRC[folder], name), os.path.join(DST, folder, name))
            n += 1
    with open(os.path.join(DST, "seeds_study.ipynb"), "w", encoding="utf-8") as f:
        json.dump(NOTEBOOK, f, indent=1)
    with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    zpath = DST + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(DST):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, DST))
    print("copied %d model files; %d code files hash-identical to kaggle_strat/" % (n, len(CODE)))
    print("wrote %s (%.1f MB)" % (zpath, os.path.getsize(zpath) / 2 ** 20))


if __name__ == "__main__":
    main()
