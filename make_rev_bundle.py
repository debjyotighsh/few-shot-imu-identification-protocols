"""Assembles bundle_rev/ and kaggle_rev.zip for run_kaggle_rev.py (evaluation_protocol.md, "Revision experiments
R1-R9"): the evaluation code of kaggle_rev/ (hash-checked copies), UCI HAR and WISDM v1.1, the data caches of
SGRD-390 (anonymised: subjects numbered, no names), WISDM-2019, HHAR, RealWorld and MotionSense, and exactly the fold
models the scoring-only runs load.
    python make_rev_bundle.py
"""
import hashlib
import json
import os
import shutil
import zipfile

import run_kaggle_rev as RK

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "bundle_rev")
ZIP = os.path.join(HERE, "kaggle_rev.zip")
CODE_DIR = os.path.join(HERE, "kaggle_rev")
CODE = ["augment.py", "data.py", "fewshot.py", "mada.py", "mldsta_paper.py", "models.py", "protocol.py", "pso.py",
        "run_baselines.py", "smo.py", "strict_eval.py"]
STRAT = os.path.join(HERE, "kaggle_strat")
MODEL_SRC = {"models_uw": os.path.join(STRAT, "models_uw"), "models_uw_mldsta": os.path.join(STRAT, "models_uw_mldsta"),
             "models_grp_mldsta": os.path.join(HERE, "results_audit", "models")}
CACHES = {"cache_sgrd.npz": os.path.join(HERE, "kaggle_own", "results_audit"),
          "cache_wisdm19.npz": os.path.join(STRAT, "results_audit"),
          "cache_hhar.npz": os.path.join(HERE, "kaggle_act", "results_audit"),
          "cache_realworld.npz": os.path.join(HERE, "kaggle_act", "results_audit"),
          "cache_motionsense.npz": os.path.join(HERE, "kaggle_act", "results_audit")}
HOURS = {"1": "R1 held-out blocks, R4 SGRD-390 fold 1, R2/R3/R8 controls, R7 position-matched F",
         "2": "R5 WISDM-2019 variants, R9 gravity and gravity frame"}


def notebook(part):
    return {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Revision experiments, part %s: %s\n" % (part, HOURS[part]), "\n",
            "Settings: **Accelerator = GPU T4 x2**, internet not needed.\n",
            "Input: the private dataset `mldsta-rev`. Then **Save Version -> Save & Run All (Commit)**.\n",
            "About 20 GPU-hours, 10 h on two GPUs; the runner stops itself at 11.3 h. If a run is left unfinished, add\n",
            "this notebook's previous output as a second input and commit again: finished subjects and trained models\n",
            "are kept. Output: `rev_kaggle_out_part%s.zip`." % part]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import os, subprocess, sys\n",
            "found = [os.path.join(r, 'run_kaggle_rev.py') for r, _, fs in os.walk('/kaggle/input', followlinks=True)\n",
            "         if 'run_kaggle_rev.py' in fs]\n",
            "dataset = [f for f in found if '/datasets/' in f]      # not the copy inside an earlier session's output\n",
            "found = dataset if len(dataset) == 1 else found\n",
            "if len(found) != 1:\n",
            "    for r, ds, fs in os.walk('/kaggle/input', followlinks=True):\n",
            "        print(r, '|', len(ds), 'dirs |', fs[:5])\n",
            "    raise SystemExit('expected one run_kaggle_rev.py, found %d: %s' % (len(found), found))\n",
            "print('runner:', found[0])\n",
            "subprocess.run(['nvidia-smi'])\n",
            "subprocess.run([sys.executable, found[0], '--part', '%s'], check=True)" % part]}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}


README = """# Revision experiments R1-R9, on Kaggle
Runs defined in evaluation_protocol.md, "Revision experiments R1-R9" (fixed 2026-12-16): held-out time blocks (R1),
controls on the activity-matched split and paired Walk -> other (R2, R3, R8), SGRD-390 fold 1 in this environment (R4),
WISDM-2019 one-factor variants (R5), position- and device-matched F (R7), gravity removal and gravity-frame rotation
(R9). R6 needs no GPU.

**Contents:** `strict_eval.py` and its modules (`kaggle_rev/`: the reported code plus opt-in conditions and flags;
reported conditions give identical rows), `higher/` (0.2.1, Apache-2.0), UCI HAR, WISDM v1.1, the caches in
`results_audit/` (SGRD-390 anonymised: subjects numbered 1-390, no names; WISDM-2019; HHAR; RealWorld; MotionSense),
the saved fold models the scoring-only runs load (`models_uw/`, `models_uw_mldsta/`, `models_grp_mldsta/`),
`run_kaggle_rev.py` and two notebooks, `rev_part1.ipynb` and `rev_part2.ipynb` (one Kaggle notebook each; they
can run at the same time).

**Output:** `/kaggle/working/rev_kaggle_out_part<n>.zip`: `rev_out/results_audit/rv_<run>.csv` and logs,
`rv_environment.txt` (library versions and pip freeze), and the models trained here. GPU T4 x2; about 20 GPU-hours per part,
one session each (a second with resume if a part runs long).
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    if os.path.exists(DST) or os.path.exists(ZIP):
        raise SystemExit("%s or %s exists; remove it first" % (DST, ZIP))
    os.makedirs(os.path.join(DST, "results_audit"))
    for f in CODE:
        shutil.copy2(os.path.join(CODE_DIR, f), DST)
        assert sha(os.path.join(CODE_DIR, f)) == sha(os.path.join(DST, f))
    shutil.copy2(os.path.join(HERE, "run_kaggle_rev.py"), DST)
    shutil.copytree(os.path.join(CODE_DIR, "higher"), os.path.join(DST, "higher"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    for d in ("UCI HAR Dataset", "Wisdm"):
        shutil.copytree(os.path.join(STRAT, d), os.path.join(DST, d))
    for f, src in CACHES.items():
        shutil.copy2(os.path.join(src, f), os.path.join(DST, "results_audit", f))
    files = sorted({rel for r in RK.RUNS for rel in r[3]})
    for rel in files:
        folder, name = rel.split("/")
        os.makedirs(os.path.join(DST, folder), exist_ok=True)
        shutil.copy2(os.path.join(MODEL_SRC[folder], name), os.path.join(DST, folder, name))
        assert sha(os.path.join(MODEL_SRC[folder], name)) == sha(os.path.join(DST, folder, name))
    for part in ("1", "2"):
        with open(os.path.join(DST, "rev_part%s.ipynb" % part), "w", encoding="utf-8") as f:
            json.dump(notebook(part), f, indent=1)
    with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(DST):
            if os.path.relpath(root, DST).split(os.sep)[0] in ("out", "__pycache__"):
                continue
            for f in fs:
                if f == "smoke_runner.txt" or f.endswith(".pyc"):
                    continue
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, DST))
    print("copied %d model files and %d caches; %d code files hash-identical to kaggle_rev/; %d runs" % (
        len(files), len(CACHES), len(CODE), len(RK.RUNS)))
    print("wrote %s (%.1f MB)" % (ZIP, os.path.getsize(ZIP) / 2 ** 20))


if __name__ == "__main__":
    main()
