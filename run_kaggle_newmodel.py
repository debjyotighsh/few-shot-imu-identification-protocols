"""New method study, development stage, with the SGRD-390 seed test, on Kaggle's GPU T4 x2
(evaluation_protocol.md, "New method study, development stage, with the SGRD-390 seed test").

Every run writes results_audit/nm_<run>.csv (accuracy) and nm_<run>_prf.csv (macro F1, precision and recall):

  UCI HAR and WISDM, conditions D, F, H-gait-k1, H-gait-k5, activity-aware scoring at alpha 0 (plain), 0.25, 0.5,
  0.75 and 1, on test and validation subjects; training seeds 0, 1 and 2 of
    c0  MC-CNN-GRU (seed 0 repeats the benchmark run, now with F1, precision and recall)
    c2  mccnngru_fft (MC-CNN-GRU + Fourier stream + consistency loss)
    c3  mccnngru_vc  (MC-CNN-GRU + consistency loss between two augmented views)
  SGRD-390, conditions S-5 and S-5-k1 (the seed test); training seeds 0, 1 and 2 of ML-DSTA, MC-CNN-GRU, AMC-CNN,
  c2 and c3.

Two workers, one per GPU, take the next run. Every run uses --resume-partial and saves its fold models, so a session
that hits the time limit loses at most the fold in progress: attach this notebook's output to the next session and
run again. Prints row counts only, never scores.

    python run_kaggle_newmodel.py                 # every run
    python run_kaggle_newmodel.py --only uw_c2_s0
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "out")
BASE = ["--subject-folds", "5", "--max-folds", "5", "--episodes", "100", "--resume-partial", "--prf"]
UW = ["--datasets", "uci,wisdm", "--conditions", "D,F,H-gait-k1,H-gait-k5", "--act-aware", "0,0.25,0.5,0.75,1",
      "--save-baselines", "results_audit/nm_models", "--load-baselines", "results_audit/nm_models"]
SG = ["--datasets", "sgrd", "--conditions", "S-5,S-5-k1", "--save-baselines", "results_audit/nm_models_sgrd",
      "--load-baselines", "results_audit/nm_models_sgrd"]
ML = ["--rules", "separate", "--pretrain-batch", "128", "--save-dir", "results_audit/nm_mldsta_sgrd"]

RUNS = []      # (run, extra arguments, _done rows when complete); longest first
for s in (0, 1, 2):
    RUNS.append(("sg_mldsta_s%d" % s, SG + ML + ["--methods", "mldsta", "--train-seed-offset", str(s),
                                                 "--tag", "seed%d" % s], 390))
for name, short in (("mccnngru_fft", "c2"), ("mccnngru_vc", "c3"), ("amccnn_full", "amc"), ("mccnngru", "c0")):
    for s in (0, 1, 2):
        RUNS.append(("sg_%s_s%d" % (short, s), SG + ["--methods", name, "--train-seed-offset", str(s)], 390))
for name, short in (("mccnngru_fft", "c2"), ("mccnngru_vc", "c3"), ("mccnngru", "c0")):
    for s in (0, 1, 2):
        RUNS.append(("uw_%s_s%d" % (short, s), UW + ["--methods", name, "--train-seed-offset", str(s)], 66))
WANT = {r[0]: r[2] for r in RUNS}


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + BASE + extra + ["--out", "results_audit/nm_%s.csv" % run]


def count(path):
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for line in fh if ",_done," in line)


def lines(path):
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for _ in fh)


def resume(work):
    """Copy result files, logs and saved models from an earlier session's output, when one is attached as input."""
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        base = os.path.basename(root)
        if base == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("nm_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
        if base in ("nm_models", "nm_models_sgrd", "nm_mldsta_sgrd"):
            os.makedirs(os.path.join(work, "results_audit", base), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", base, f))
    for run, _, want in RUNS:
        n = count(os.path.join(work, "results_audit", "nm_%s.csv" % run))
        if n:
            print("resumed %s: %d of %d _done rows" % (run, n, want), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of runs; empty for all")
    ap.add_argument("--hours", type=float, default=11.3, help="stop and save before Kaggle's 12 h session limit")
    args = ap.parse_args()
    t0 = time.time()
    work = os.path.join(OUT, "mldsta")
    if os.path.abspath(HERE) != os.path.abspath(work):      # Kaggle's input is read-only
        shutil.copytree(HERE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    os.makedirs(os.path.join(work, "results_audit"), exist_ok=True)
    resume(work)
    import numpy, scipy, sklearn, torch
    versions = "torch %s, CUDA %s, numpy %s, scipy %s, scikit-learn %s, python %s | GPUs: %s" % (
        torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__, sklearn.__version__,
        sys.version.split()[0], [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print(versions, flush=True)
    wanted = set(filter(None, args.only.split(",")))
    done = lambda r: count(os.path.join(work, "results_audit", "nm_%s.csv" % r)) >= WANT[r]
    todo = [r for r in RUNS if (not wanted or r[0] in wanted) and not done(r[0])]
    print("%d runs to do" % len(todo), flush=True)
    lock, stop, running = threading.Lock(), threading.Event(), {}

    def take():
        with lock:
            return todo.pop(0) if todo else None

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        while not stop.is_set():
            r = take()
            if r is None:
                return
            run, extra, want = r
            with open(os.path.join(work, "results_audit", "nm_%s.log" % run), "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode,
                count(os.path.join(work, "results_audit", "nm_%s.csv" % run)), want), flush=True)

    n_gpu = max(1, torch.cuda.device_count())
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(60)
        if (time.time() - t0) / 3600 > args.hours:
            print("session limit near; stopping, finished folds are kept", flush=True)
            stop.set()
            for run, p in running.values():
                if p.poll() is None:
                    p.terminate()
            break
    for th in threads:
        th.join()
    left = [r for r, _, _ in RUNS if (not wanted or r in wanted) and not done(r)]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "newmodel_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(os.path.join(work, "results_audit")):
            for f in files:
                if f.startswith("nm_") or os.path.basename(root) in ("nm_models", "nm_models_sgrd", "nm_mldsta_sgrd"):
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, work).replace(os.sep, "/"))
    print("wrote", os.path.join(OUT, "newmodel_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
