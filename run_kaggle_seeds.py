"""Training-seed repeats of the principal methods on UCI HAR and WISDM (evaluation_protocol.md, "Training-seed repeats
of the principal methods on UCI HAR and WISDM", fixed 2026-12-13 before any code or run).

Conditions B, H-har-k1, F-strat and H-gait-k1-strat, 5 folds, 100 episodes, seeds 1 and 2 (seed 0 is the reported run):
  sd_mldsta_s<k>     MDST-Net, the fusion study's fullseed<k> models (models_mldsta/), scored, not retrained
  sd_mccnngru_s<k>   MC-CNN-GRU, the method study's mccnngru_s<k> models (models_mcc/), scored, not retrained
  sd_<b>_s<k>        AMC-CNN (restored) and WISNet, trained with --train-seed-offset k and saved (models_new/)

The code is the matched run's (kaggle_strat/, hash-identical). Before anything runs, every model file a scoring run
needs is checked; a missing file stops the runner. After each run: model loads and trainings counted in its log, and
for training runs the saved model files. Prints row counts and these checks only, never scores.

Two workers, one per GPU. --resume-partial: a session that stops early keeps finished subjects; attach its output to
the next session and run again (saved models of training runs are restored too).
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
COND = ["--conditions", "B,H-har-k1,F-strat,H-gait-k1-strat", "--episodes", "100", "--resume-partial"]
UW = ["--datasets", "uci,wisdm", "--subject-folds", "5", "--max-folds", "5"]
ML = ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128", "--fixed-score-seed", "--variant", "full"]
UW_SEEDS = {"UCIHAR": [3042, 6042, 10042, 18042, 30042], "WISDM": [4042, 7042, 12042, 26042, 28042]}
TRAINED = ("amccnn_full", "wisnet")

# (run, arguments, _done rows when complete, model files needed, kind)
RUNS = []
for b in TRAINED:                                       # the training runs first: they take longest
    for k in (1, 2):
        RUNS.append(("sd_%s_s%d" % (b, k), UW + ["--methods", b, "--train-seed-offset", str(k),
                                                  "--save-baselines", "models_new", "--load-baselines", "models_new"],
                     66, [], "train"))
for k in (1, 2):
    RUNS.append(("sd_mldsta_s%d" % k, UW + ML + ["--tag", "seed%d" % k, "--load-from", "fullseed%d" % k,
                                                  "--save-dir", "models_mldsta", "--train-seed-offset", str(k)], 66,
                 ["models_mldsta/%s_fullseed%d_%d.pt" % (d, k, s) for d, ss in UW_SEEDS.items() for s in ss], "load"))
    RUNS.append(("sd_mccnngru_s%d" % k, UW + ["--methods", "mccnngru", "--train-seed-offset", str(k),
                                               "--load-baselines", "models_mcc"], 66,
                 ["models_mcc/mccnngru_s%d_%s_%d.pt" % (k, d, f) for d in UW_SEEDS for f in range(5)], "load"))


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + COND + extra + ["--out", "results_audit/sd_%s.csv" % run[3:]]


def outfile(work, run):
    return os.path.join(work, "results_audit", "sd_%s.csv" % run[3:])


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
    """(models loaded, models trained) counted in a run's log."""
    if not os.path.exists(path):
        return 0, 0
    text = open(path, errors="replace").read()
    return text.count("  loaded "), text.count("trained in")


def saved(work, run):
    b, k = run[3:].rsplit("_s", 1)
    return sum(os.path.exists(os.path.join(work, "models_new", "%s_s%s_%s_%d.pt" % (b, k, d, f)))
               for d in UW_SEEDS for f in range(5))


def resume(work):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        base = os.path.basename(root)
        for f in files:
            src = os.path.join(root, f)
            if base == "results_audit" and f.startswith("sd_") and f.endswith((".csv", ".log")):
                dst = os.path.join(work, "results_audit", f)
                if lines(src) >= lines(dst):
                    shutil.copy(src, dst)
            elif base == "models_new" and f.endswith(".pt"):
                os.makedirs(os.path.join(work, "models_new"), exist_ok=True)
                shutil.copy(src, os.path.join(work, "models_new", f))
    for run, _, n, _, _ in RUNS:
        k = count(outfile(work, run))
        if k:
            print("resumed %s: %d of %d _done rows" % (run, k, n), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of runs; empty for all")
    ap.add_argument("--hours", type=float, default=11.3, help="stop and save before the 12 h session limit")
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
    done = lambda r: count(outfile(work, r[0])) >= r[2]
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
            run, extra, n, _, kind = r
            logp = os.path.join(work, "results_audit", "sd_%s.log" % run[3:])
            with open(logp, "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            loaded, trained = log_check(logp)
            if kind == "load":
                check = "CHECK: a model was trained or not loaded" if trained or loaded < 10 else "all models loaded"
            else:
                check = "%d of 10 models saved, %d trainings logged" % (saved(work, run), trained)
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows, %s" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode, count(outfile(work, run)), n, check), flush=True)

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
    with zipfile.ZipFile(os.path.join(OUT, "seeds_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(os.path.join(work, "results_audit"))):
            if f.startswith("sd_"):
                z.write(os.path.join(work, "results_audit", f), "results_audit/" + f)
        mdir = os.path.join(work, "models_new")
        if os.path.isdir(mdir):
            for f in sorted(os.listdir(mdir)):
                z.write(os.path.join(mdir, f), "models_new/" + f)
    print("wrote", os.path.join(OUT, "seeds_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
