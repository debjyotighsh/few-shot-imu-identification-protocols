"""Self-inclusion check on Kaggle's GPU T4 x2 (evaluation_protocol.md, "Self-inclusion check: leave-one-out
prototypes in the inner loop").

Four runs on UCI HAR and WISDM, 5 subject folds, identification (F) only, 100 episodes per test subject, each with
its own result file results_audit/loo_<run>.csv:

  - looR_uci, looR_wisdm: the identification encoder meta-trained with leave-one-out (LOO) prototypes in the inner
    loop, saved under the tag looR, and scored with LOO adaptation;
  - looT: the reported fold models in models_in/, adapted with LOO prototypes and scored;
  - looRstd (descriptive): the looR models scored with the standard adaptation; it waits for both looR runs.

Two workers, one per GPU, take the next run whose prerequisites are finished. Every run uses --resume-partial and
saves its fold models, so a session that hits the time limit loses at most the fold in progress: attach this
notebook's output to the next session and run again. Prints row counts only, never scores.

    python run_kaggle_loo.py                 # every run
    python run_kaggle_loo.py --only looT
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
COMMON = ["--methods", "mldsta", "--subject-folds", "5", "--max-folds", "5", "--episodes", "100",
          "--rules", "separate", "--conditions", "F", "--pretrain-batch", "128", "--resume-partial",
          "--adapt-grid", "0.01;5"]
LOO_MODELS = ["--save-dir", "results_audit/loo_models"]
# (run, extra arguments, prerequisites, _done rows when complete: 30 UCI HAR + 36 WISDM test subjects)
RUNS = [
    ("looR_uci", ["--datasets", "uci", "--id-only", "--loo-inner", "--log-training", "--tag", "looR"] + LOO_MODELS, [], 30),
    ("looR_wisdm", ["--datasets", "wisdm", "--id-only", "--loo-inner", "--log-training", "--tag", "looR"] + LOO_MODELS, [], 36),
    ("looT", ["--datasets", "uci,wisdm", "--load-from", "mldsta", "--save-dir", "models_in", "--loo-inner",
              "--tag", "looT"], [], 66),
    ("looRstd", ["--datasets", "uci,wisdm", "--load-from", "looR", "--tag", "looRstd"] + LOO_MODELS,
     ["looR_uci", "looR_wisdm"], 66),
]
WANT = {r[0]: r[3] for r in RUNS}


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + COMMON + extra + ["--out", "results_audit/loo_%s.csv" % run]


def count(path, done=True):
    """_done rows, or with done=False every result row."""
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for line in fh if (",_done," in line) == done and not line.startswith("dataset"))


def lines(path):
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for _ in fh)


def resume(work):
    """Copy result files, logs and fold models from an earlier session's output, when one is attached as input."""
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if os.path.basename(root) == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("loo_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
        if os.path.basename(root) == "loo_models":
            os.makedirs(os.path.join(work, "results_audit", "loo_models"), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", "loo_models", f))
    for run, _, _, want in RUNS:
        n = count(os.path.join(work, "results_audit", "loo_%s.csv" % run))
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
    done = lambda r: count(os.path.join(work, "results_audit", "loo_%s.csv" % r)) >= WANT[r]
    chosen = lambda r: r in wanted if wanted else True
    todo = [r for r in RUNS if chosen(r[0]) and not done(r[0])]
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
            run, extra, _, want = r
            with open(os.path.join(work, "results_audit", "loo_%s.log" % run), "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode,
                count(os.path.join(work, "results_audit", "loo_%s.csv" % run)), want), flush=True)
            if p.returncode != 0 and not stop.is_set():      # don't let a failed prerequisite hold the queue forever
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
    left = [r for r, _, _, _ in RUNS if chosen(r) and not done(r)]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "loo_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(os.path.join(work, "results_audit")):
            for f in files:
                if f.startswith("loo_") or os.path.basename(root) == "loo_models":
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, work).replace(os.sep, "/"))
    print("wrote", os.path.join(OUT, "loo_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
