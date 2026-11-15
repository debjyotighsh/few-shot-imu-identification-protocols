"""Assembles kaggle_own/ and kaggle_own.zip for run_kaggle_own.py: the evaluation code (hash-identical), UCI HAR,
WISDM v1.1, the anonymised SGRD-390 cache, and exactly the saved fold models the runs need.

    python make_own_bundle.py

SGRD-390 models are spread over the folders of the runs that trained them; each file is looked up in all of them,
and two copies of one file must be identical.
"""
import hashlib
import json
import os
import shutil
import zipfile

import run_kaggle_own as RK

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_audit")
DST = os.path.join(HERE, "kaggle_own")
CODE = ["augment.py", "data.py", "fewshot.py", "mada.py", "mldsta_paper.py", "models.py", "protocol.py", "pso.py",
        "run_baselines.py", "smo.py", "strict_eval.py", "run_kaggle_own.py"]
SOURCES = {
    "models_uw": [os.path.join(RES, "baselines")],
    "models_uw_mldsta": [os.path.join(RES, "models")],
    "models_sg": [os.path.join(RES, "baselines_sgrd"), os.path.join(RES, "kaggle_s1", "results_audit", "baselines_sgrd"),
                  os.path.join(RES, "kaggle_s2", "results_audit", "baselines_sgrd")],
    # The reported folds 2 and 4 were trained and scored in Kaggle session 2 ("Folds 2 and 4 moved to Kaggle"); the
    # laptop's copies of those two models (seeds 352042, 389042) belong to the set-aside laptop runs. The Kaggle
    # folders therefore come first, and the laptop folder supplies only fold 1 (seed 27042).
    "models_sg_mldsta": [os.path.join(RES, "kaggle_s2", "results_audit", "mldsta_sgrd"),
                         os.path.join(RES, "kaggle_s1", "results_audit", "mldsta_sgrd"), os.path.join(RES, "mldsta_sgrd")]}
PRIORITY = {"models_sg_mldsta"}      # first hit wins; elsewhere every copy must be identical
NOTEBOOK = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# Own-query identification scores\n", "\n",
        "Settings: **Accelerator = GPU T4 x2**, internet not needed.\n",
        "Input: the private dataset `mldsta-own` only. Then **Save Version → Save & Run All (Commit)**.\n",
        "Scoring only, from saved models; nothing is trained. If the session stops early, add this notebook's\n",
        "previous output as a second input and commit again: finished subjects are kept."]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import os, subprocess, sys\n",
        "found = [os.path.join(r, 'run_kaggle_own.py') for r, _, fs in os.walk('/kaggle/input', followlinks=True)\n",
        "         if 'run_kaggle_own.py' in fs]\n",
        "dataset = [f for f in found if '/datasets/' in f]      # not the copy inside an earlier session's output\n",
        "found = dataset if len(dataset) == 1 else found\n",
        "if len(found) != 1:\n",
        "    for r, ds, fs in os.walk('/kaggle/input', followlinks=True):\n",
        "        print(r, '|', len(ds), 'dirs |', fs[:5])\n",
        "    raise SystemExit('expected one run_kaggle_own.py, found %d: %s' % (len(found), found))\n",
        "print('runner:', found[0])\n",
        "subprocess.run(['nvidia-smi'])\n",
        "subprocess.run([sys.executable, found[0]], check=True)"]}],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4, "nbformat_minor": 5}
README = """# Own-query identification scores, on Kaggle

Re-scores the reported episodes from the saved fold models with only the test subject's own queries
(evaluation_protocol.md, "Own-query identification scores"). Nothing is trained.

- SGRD-390, 5 folds: S-5-own, S-5-k1-own and S-50-own, ML-DSTA (one run per fold) and the eleven baselines.
- UCI HAR and WISDM, 5 folds: F-own and H-gait-k1-own, all twelve methods.

**Contents:** the evaluation code (hash-identical to the laptop's), UCI HAR, WISDM v1.1, the anonymised SGRD-390
cache (subjects numbered 1-390; no names), `higher/` (0.2.1, Apache-2.0), the saved fold models (`models_sg/`,
`models_sg_mldsta/`, `models_uw/`, `models_uw_mldsta/`), `run_kaggle_own.py` and `own_study.ipynb`.

**Checks built in:** the runner stops before anything runs if a model file is missing, and after each run it prints
how many models were loaded and whether anything was trained.

**Output:** `/kaggle/working/own_kaggle_out.zip` with `results_audit/ow_<run>.csv` and logs. Complete at 78 (one
SGRD-390 fold), 390 (SGRD-390) or 66 (UCI HAR + WISDM) `_done` rows. GPU T4 x2; the runner stops itself at 11.3 h,
and a second session is expected.
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def find(folder, name):
    hits = [os.path.join(d, name) for d in SOURCES[folder] if os.path.exists(os.path.join(d, name))]
    if not hits:
        raise SystemExit("not found: %s/%s" % (folder, name))
    if folder in PRIORITY:
        if len(hits) > 1:
            print("  %s: using %s (other copies: %d)" % (name, os.path.relpath(hits[0], RES), len(hits) - 1))
        return hits[0]
    if len({sha(h) for h in hits}) > 1:
        raise SystemExit("copies differ: %s" % hits)
    return hits[0]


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
    shutil.copy2(os.path.join(HERE, "kaggle_newmodel", "results_audit", "cache_sgrd.npz"),
                 os.path.join(DST, "results_audit"))
    files = sorted({f for r in RK.RUNS for f in r[3]})
    for rel in files:
        folder, name = rel.split("/")
        os.makedirs(os.path.join(DST, folder), exist_ok=True)
        shutil.copy2(find(folder, name), os.path.join(DST, folder, name))
    with open(os.path.join(DST, "own_study.ipynb"), "w", encoding="utf-8") as f:
        json.dump(NOTEBOOK, f, indent=1)
    with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    zpath = DST + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(DST):
            for f in fs:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, DST))
    print("copied %d model files; %d code files hash-identical" % (len(files), len(CODE)))
    print("wrote %s (%.1f MB)" % (zpath, os.path.getsize(zpath) / 2 ** 20))


if __name__ == "__main__":
    main()
