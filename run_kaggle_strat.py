"""Activity-stratified non-overlapping sampling: conditions D-strat and F-strat scored from the saved fold models, no
training; C and E come from the condition-E run (evaluation_protocol.md, "Activity-stratified non-overlapping sampling").

  D-strat  familiar distractors, stratified non-overlapping
  F-strat  unseen distractors,   stratified non-overlapping

The models, runs and checks are those of the condition-E run (run_kaggle_e2x2.py); each run writes
results_audit/st_<run>.csv:
  uw_<method>   UCI HAR and WISDM, 5 folds: ML-DSTA (models_uw_mldsta/) and the eleven baselines (models_uw/);
  w19_<method>  WISDM-2019, 10 folds: ML-DSTA seed 0 (models_w19_mldsta/), and MC-CNN-GRU, C2, C3 and AMC-CNN with
                training seeds 0-2 (models_w19/).

Before anything runs, every model file the runs need is checked; a missing file stops the runner, because
strict_eval.py would otherwise train a new model in its place. After each run, the number of "loaded" lines in its
log is checked against the number of folds, and no "trained in" line may appear. Prints row counts only, never scores.

Two workers, one per GPU. Every run uses --resume-partial: a session that stops early keeps finished subjects; attach
its output to the next session and run again.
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
COND = ["--conditions", "D-strat,F-strat", "--episodes", "100", "--resume-partial"]
UW = ["--datasets", "uci,wisdm", "--subject-folds", "5", "--max-folds", "5"]
W19 = ["--datasets", "wisdm19", "--subject-folds", "10", "--max-folds", "10"]
ML = ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128", "--tag", "strat", "--fixed-score-seed"]
BASELINES = ["mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
             "smodnn_full", "protonet", "matching_full"]
UW_SEEDS = {"UCIHAR": [3042, 6042, 10042, 18042, 30042], "WISDM": [4042, 7042, 12042, 26042, 28042]}
W19_SEEDS = [1600042, 1605042, 1606042, 1615042, 1626042, 1627042, 1628042, 1629042, 1636042, 1645042]

# (run, arguments, _done rows when complete, model files needed, folds whose models must be loaded)
RUNS = [("uw_mldsta", UW + ML + ["--load-from", "mldsta", "--save-dir", "models_uw_mldsta"], 66,
         ["models_uw_mldsta/%s_mldsta_%d.pt" % (d, s) for d, ss in UW_SEEDS.items() for s in ss], 10)]
for b in BASELINES:
    RUNS.append(("uw_%s" % b, UW + ["--methods", b, "--load-baselines", "models_uw"], 66,
                 ["models_uw/%s_%s_%d.pt" % (b, d, k) for d in UW_SEEDS for k in range(5)], 10))
RUNS.append(("w19_mldsta", W19 + ML + ["--load-from", "seed0", "--save-dir", "models_w19_mldsta"], 51,
             ["models_w19_mldsta/WISDM-2019_seed0_%d.pt" % s for s in W19_SEEDS], 10))
for b in ("mccnngru", "mccnngru_fft", "mccnngru_vc", "amccnn_full"):
    for s in (0, 1, 2):
        row = b + ("_s%d" % s if s else "")
        RUNS.append(("w19_%s_s%d" % (b, s), W19 + ["--methods", b, "--train-seed-offset", str(s),
                                                    "--load-baselines", "models_w19"], 51,
                     ["models_w19/%s_WISDM-2019_%d.pt" % (row, k) for k in range(10)], 10))
RUNS.insert(1, RUNS.pop(next(i for i, r in enumerate(RUNS) if r[0] == "w19_mldsta")))      # the two slow runs first


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + COND + extra + ["--out", "results_audit/st_%s.csv" % run]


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


def log_check(path):
    """(models loaded, trained) counted in a run's log."""
    if not os.path.exists(path):
        return 0, 0
    text = open(path, errors="replace").read()
    return text.count("  loaded "), text.count("trained in")


def resume(work):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if os.path.basename(root) == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("st_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
    for run, _, n, _, _ in RUNS:
        k = count(os.path.join(work, "results_audit", "st_%s.csv" % run))
        if k:
            print("resumed %s: %d of %d _done rows" % (run, k, n), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of runs; empty for all")
    ap.add_argument("--hours", type=float, default=3.7, help="stop and save before the 4 h limit (submission deadline)")
    args = ap.parse_args()
    t0 = time.time()
    work = os.path.join(OUT, "mldsta")
    if os.path.abspath(HERE) != os.path.abspath(work):      # Kaggle's input is read-only
        shutil.copytree(HERE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    os.makedirs(os.path.join(work, "results_audit"), exist_ok=True)
    wanted = set(filter(None, args.only.split(",")))
    runs = [r for r in RUNS if not wanted or r[0] in wanted]
    missing = [f for r in runs for f in r[3] if not os.path.exists(os.path.join(work, f))]
    if missing:
        raise SystemExit("%d model files missing, nothing run (a missing file would be retrained):\n  %s"
                         % (len(missing), "\n  ".join(missing[:20])))
    print("all %d model files present" % sum(len(r[3]) for r in runs), flush=True)
    resume(work)
    import numpy, scipy, sklearn, torch
    versions = "torch %s, CUDA %s, numpy %s, scipy %s, scikit-learn %s, python %s | GPUs: %s" % (
        torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__, sklearn.__version__,
        sys.version.split()[0], [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print(versions, flush=True)
    done = lambda r: count(os.path.join(work, "results_audit", "st_%s.csv" % r[0])) >= r[2]
    todo = [r for r in runs if not done(r)]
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
            run, extra, n, _, folds = r
            logp = os.path.join(work, "results_audit", "st_%s.log" % run)
            with open(logp, "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            loaded, trained = log_check(logp)
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows, %d model loads (%d folds), %s" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode,
                count(os.path.join(work, "results_audit", "st_%s.csv" % run)), n, loaded, folds,
                "CHECK: a model was trained or not loaded" if trained or loaded < folds else "all models loaded"),
                flush=True)

    n_gpu = max(1, torch.cuda.device_count())
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(30)
        if (time.time() - t0) / 3600 > args.hours:
            print("session limit near; stopping, finished subjects are kept", flush=True)
            stop.set()
            for run, p in running.values():
                if p.poll() is None:
                    p.terminate()
            break
    for th in threads:
        th.join()
    left = [r[0] for r in runs if not done(r)]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "strat_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(os.path.join(work, "results_audit"))):
            if f.startswith("st_"):
                z.write(os.path.join(work, "results_audit", f), "results_audit/" + f)
    print("wrote", os.path.join(OUT, "strat_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
