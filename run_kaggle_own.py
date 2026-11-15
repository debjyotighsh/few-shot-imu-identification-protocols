"""Own-query identification scores from the saved fold models, no training (evaluation_protocol.md, "Own-query
identification scores"). Each episode is the reported one; only the test subject's own queries are scored.

Runs, each writing results_audit/ow_<run>.csv:
  sg_mldsta_f<k>  SGRD-390 fold k (1-5), ML-DSTA, S-5-own, S-5-k1-own, S-50-own (models_sg_mldsta/)
  sg_<baseline>   SGRD-390, all five folds, the eleven baselines (models_sg/)
  uw_mldsta, uw_<baseline>  UCI HAR and WISDM, F-own and H-gait-k1-own (models_uw_mldsta/, models_uw/)

Before anything runs, every model file the runs need is checked: strict_eval.py would train a new model in place of a
missing one. After each run, the number of models loaded and whether anything was trained are printed. Row counts
only, never scores. Two workers, one per GPU; the five ML-DSTA SGRD-390 folds go first. Every run uses
--resume-partial: attach this notebook's output to the next session and run again.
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
SG = ["--datasets", "sgrd", "--subject-folds", "5", "--max-folds", "5", "--episodes", "100", "--resume-partial",
      "--conditions", "S-5-own,S-5-k1-own,S-50-own"]
UW = ["--datasets", "uci,wisdm", "--subject-folds", "5", "--max-folds", "5", "--episodes", "100", "--resume-partial",
      "--conditions", "F-own,H-gait-k1-own"]
ML = ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128", "--tag", "own", "--fixed-score-seed"]
BASELINES = ["mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
             "smodnn_full", "protonet", "matching_full"]
SG_SEEDS = [27042, 352042, 366042, 377042, 389042]
UW_SEEDS = {"UCIHAR": [3042, 6042, 10042, 18042, 30042], "WISDM": [4042, 7042, 12042, 26042, 28042]}
SG_FOLD = {1: 78, 2: 78, 3: 78, 4: 78, 5: 78}

# (run, arguments, _done rows when complete, model files needed, model loads expected)
RUNS = [("sg_mldsta_f%d" % k, SG + ML + ["--folds", str(k), "--load-from", "mldsta", "--save-dir", "models_sg_mldsta"],
         SG_FOLD[k], ["models_sg_mldsta/SGRD-390_mldsta_%d.pt" % s for s in SG_SEEDS], 1) for k in range(1, 6)]
RUNS.append(("uw_mldsta", UW + ML + ["--load-from", "mldsta", "--save-dir", "models_uw_mldsta"], 66,
             ["models_uw_mldsta/%s_mldsta_%d.pt" % (d, s) for d, ss in UW_SEEDS.items() for s in ss], 10))
for b in BASELINES:
    RUNS.append(("sg_%s" % b, SG + ["--methods", b, "--load-baselines", "models_sg"], 390,
                 ["models_sg/%s_SGRD-390_%d.pt" % (b, k) for k in range(5)], 5))
for b in BASELINES:
    RUNS.append(("uw_%s" % b, UW + ["--methods", b, "--load-baselines", "models_uw"], 66,
                 ["models_uw/%s_%s_%d.pt" % (b, d, k) for d in UW_SEEDS for k in range(5)], 10))


def command(run, extra):
    return [sys.executable, "strict_eval.py"] + extra + ["--out", "results_audit/ow_%s.csv" % run]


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
    if not os.path.exists(path):
        return 0, 0
    text = open(path, errors="replace").read()
    return text.count("  loaded "), text.count("trained in")


def resume(work):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if os.path.basename(root) == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("ow_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
    for run, _, n, _, _ in RUNS:
        k = count(os.path.join(work, "results_audit", "ow_%s.csv" % run))
        if k:
            print("resumed %s: %d of %d _done rows" % (run, k, n), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of runs; empty for all")
    ap.add_argument("--hours", type=float, default=11.3, help="stop and save before the session limit")
    args = ap.parse_args()
    t0 = time.time()
    work = os.path.join(OUT, "mldsta")
    if os.path.abspath(HERE) != os.path.abspath(work):      # Kaggle's input is read-only
        shutil.copytree(HERE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    os.makedirs(os.path.join(work, "results_audit"), exist_ok=True)
    wanted = set(filter(None, args.only.split(",")))
    runs = [r for r in RUNS if not wanted or r[0] in wanted]
    missing = sorted({f for r in runs for f in r[3] if not os.path.exists(os.path.join(work, f))})
    if missing:
        raise SystemExit("%d model files missing, nothing run (a missing file would be retrained):\n  %s"
                         % (len(missing), "\n  ".join(missing[:20])))
    print("all %d model files present" % len({f for r in runs for f in r[3]}), flush=True)
    resume(work)
    import numpy, scipy, sklearn, torch
    versions = "torch %s, CUDA %s, numpy %s, scipy %s, scikit-learn %s, python %s | GPUs: %s" % (
        torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__, sklearn.__version__,
        sys.version.split()[0], [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print(versions, flush=True)
    done = lambda r: count(os.path.join(work, "results_audit", "ow_%s.csv" % r[0])) >= r[2]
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
            run, extra, n, _, loads = r
            logp = os.path.join(work, "results_audit", "ow_%s.log" % run)
            with open(logp, "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(run, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            loaded, trained = log_check(logp)
            if trained:
                state = "CHECK: a model was trained"
            elif stop.is_set():
                state = "stopped at the session limit; resumes in the next session"
            elif loaded < loads:
                state = "CHECK: fewer models loaded than expected"
            else:
                state = "all models loaded"
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows, %d model loads (%d expected), %s" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode,
                count(os.path.join(work, "results_audit", "ow_%s.csv" % run)), n, loaded, loads, state), flush=True)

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
    with zipfile.ZipFile(os.path.join(OUT, "own_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(os.path.join(work, "results_audit"))):
            if f.startswith("ow_"):
                z.write(os.path.join(work, "results_audit", f), "results_audit/" + f)
    print("wrote", os.path.join(OUT, "own_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
