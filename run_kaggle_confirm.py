"""Confirmatory stage of the new method study on WISDM-2019 (the WISDM Smartphone and Smartwatch Activity and
Biometrics Dataset, phone), on Kaggle's GPU T4 x2 (evaluation_protocol.md, "New method study, confirmatory stage").

Every run writes results_audit/cf_<run>.csv (accuracy), cf_<run>_prf.csv (macro F1, precision, recall) and, for
the activity-aware runs, cf_<run>_val.csv (validation subjects). Folds: FOLDS subject-independent folds.

  std runs: conditions A, B, C, D, F, H-har-k1, H-gait-k1 (the protocol comparison and the strict conditions),
            fold models saved;
  aa runs:  conditions D, F, H-gait-k1, H-gait-k5 with activity-aware scoring at alpha 0, 0.25, 0.5, 0.75 and 1,
            on test and validation subjects, from the saved models; each waits for its std run.
Methods: C0 (MC-CNN-GRU), C2 (mccnngru_fft), C3 (mccnngru_vc) and AMC-CNN with training seeds 0, 1 and 2, and
ML-DSTA with seed 0 (std conditions only).

Two workers, one per GPU, take the next run whose prerequisite is finished. Every run uses --resume-partial and
saves its fold models, so a session that hits the time limit loses at most the fold in progress: attach this
notebook's output to the next session and run again. Prints row counts only, never scores.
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
FOLDS = "10"
N_SUBJECTS = 51
BASE = ["--datasets", "wisdm19", "--subject-folds", FOLDS, "--max-folds", FOLDS, "--episodes", "100",
        "--resume-partial", "--prf"]
SAVE = ["--save-baselines", "results_audit/cf_models", "--load-baselines", "results_audit/cf_models"]
STD = ["--conditions", "A,B,C,D,F,H-har-k1,H-gait-k1"]
AA = ["--conditions", "D,F,H-gait-k1,H-gait-k5", "--act-aware", "0,0.25,0.5,0.75,1"]

RUNS = [("mldsta_s0", STD + ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128",
                             "--save-dir", "results_audit/cf_mldsta", "--tag", "seed0"], [])]
for name, short in (("amccnn_full", "amc"), ("mccnngru_vc", "c3"), ("mccnngru_fft", "c2"), ("mccnngru", "c0")):
    for s in (0, 1, 2):
        seed = ["--methods", name, "--train-seed-offset", str(s)]
        RUNS.append(("std_%s_s%d" % (short, s), STD + SAVE + seed, []))
        RUNS.append(("aa_%s_s%d" % (short, s), AA + SAVE + seed, ["std_%s_s%d" % (short, s)]))


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + BASE + extra + ["--out", "results_audit/cf_%s.csv" % run]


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
                if f.startswith("cf_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
        if base in ("cf_models", "cf_mldsta"):
            os.makedirs(os.path.join(work, "results_audit", base), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", base, f))
    for run, _, _ in RUNS:
        n = count(os.path.join(work, "results_audit", "cf_%s.csv" % run))
        if n:
            print("resumed %s: %d of %d _done rows" % (run, n, N_SUBJECTS), flush=True)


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
    done = lambda r: count(os.path.join(work, "results_audit", "cf_%s.csv" % r)) >= N_SUBJECTS
    todo = [r for r in RUNS if (not wanted or r[0] in wanted) and not done(r[0])]
    print("%d runs to do" % len(todo), flush=True)
    lock, stop, running = threading.Lock(), threading.Event(), {}

    def take():
        """The next run whose prerequisites are finished; None when nothing is left; "wait" otherwise."""
        with lock:
            for r in todo:
                if all(done(p) for p in r[2]):
                    todo.remove(r)
                    return r
            return "wait" if todo else None

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        while not stop.is_set():
            r = take()
            if r is None:
                return
            if r == "wait":
                time.sleep(60)
                continue
            run, extra, _ = r
            with open(os.path.join(work, "results_audit", "cf_%s.log" % run), "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode,
                count(os.path.join(work, "results_audit", "cf_%s.csv" % run)), N_SUBJECTS), flush=True)
            if p.returncode != 0 and not stop.is_set():      # don't let a failed prerequisite hold the queue
                with lock:
                    todo[:] = [x for x in todo if run not in x[2]]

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
    with zipfile.ZipFile(os.path.join(OUT, "confirm_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(os.path.join(work, "results_audit")):
            for f in files:
                if f.startswith("cf_") or os.path.basename(root) in ("cf_models", "cf_mldsta"):
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, work).replace(os.sep, "/"))
    print("wrote", os.path.join(OUT, "confirm_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
