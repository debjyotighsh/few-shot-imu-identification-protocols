"""Revision experiments R1-R9 on Kaggle (evaluation_protocol.md, "Revision experiments R1-R9", fixed 2026-12-16).

Code: kaggle_rev/ (kaggle_strat/ plus opt-in conditions and flags; reported conditions give identical rows, checked
before the bundle was built). Every run writes results_audit/<run>.csv and .log:
  rv_ho_<m>        R1   UCI HAR + WISDM, 5 folds, the twelve methods retrained without the last 30% of each training
                        subject's windows per activity (identification models only); saved to models_ho*/
  rv_ctl_<m>       R2, R3, R8  UCI HAR + WISDM, 5 folds, the twelve methods' saved fold models: controls on the
                        activity-matched split, paired Walk -> other, and the same-session reference conditions
  rv_grp_<m>       R7   HHAR, RealWorld, MotionSense, 3 folds: ML-DSTA (saved models), MC-CNN-GRU and ProtoNet
                        (retrained, saved to models_grp/); B, F, XG-within, XG-cross, F-strat, F-gstrat
  rv_grav_<v>_<ds>_<m>  R9   nograv / gframe (and full where no reference exists); UCI HAR 5 folds, MotionSense 3
  rv_w19<v>_<m>    R5   WISDM-2019: a = 5 folds, b = 23 training subjects, c = accelerometer x, y, z + magnitude
  rv_sg1_<m>       R4   SGRD-390 fold 1, the twelve methods retrained in this environment; saved to models_sgf1/
Library versions and `pip freeze` go to results_audit/rv_environment.txt.

Before anything runs, the model files of the scoring-only runs are checked; a missing file stops the runner (it would
otherwise be retrained). After each run the log is checked: scoring-only runs must load every model and train
nothing. Prints row counts and these checks only, never scores.

Two workers, one per GPU, longest runs first. --resume-partial everywhere, and training runs reload their own saved
models: a session that stops early keeps finished subjects and trained models; add its output as an input to the next
session and commit again.
Two parts, one Kaggle notebook each, about 20 GPU-hours (10 h on T4 x2) apiece:
  part 1  R1, R4, R2/R3/R8, R7   (rv_ho_, rv_sg1_, rv_ctl_, rv_grp_)
  part 2  R5, R9                 (rv_w19, rv_grav_)
    python run_kaggle_rev.py --part 1|2 [--only prefix,prefix] [--smoke]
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
EP = ["--episodes", "100", "--resume-partial"]
ML = ["--methods", "mldsta", "--rules", "separate", "--pretrain-batch", "128", "--fixed-score-seed"]
BASELINES = ["mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "idnet_full",
             "smodnn_full", "protonet", "matching_full"]
UW = ["--datasets", "uci,wisdm", "--subject-folds", "5", "--max-folds", "5"]
UW_SEEDS = {"UCIHAR": [3042, 6042, 10042, 18042, 30042], "WISDM": [4042, 7042, 12042, 26042, 28042]}
GRP = ["--datasets", "hhar,realworld,motionsense", "--subject-folds", "3", "--max-folds", "3"]
GRP_SEEDS = {"HHAR": [4042, 3042, 2042], "RealWorld": [7042, 12042, 5042], "MotionSense": [17042, 7042, 15042]}
SMOKE = ["--folds", "1", "--epochs", "2", "--meta-epochs", "2", "--episodes", "3", "--episodes-per-epoch", "5"]

R1 = "C,E,D-strat,F-strat,C-tr,D-tr-strat,C-ho,D-ho-strat,E-ho,F-ho-strat,CS-ho,CS-ho-strat"
R2 = ("B,C,E,D-strat,F-strat,C-static,C-gal3,C-gal6,V-eer,V-tar1,F-noise,F-drop,C-walk,C-walk-other,"
      "C-static-strat,C-gal3-strat,C-gal6-strat,V-eer-strat,V-tar1-strat,F-noise-strat,F-drop-strat,"
      "C-walk-p,C-walk-other-p,C-walk-q1-p,C-walk-q2-p,C-walk-q3-p")
R7 = "B,F,XG-within,XG-cross,F-strat,F-gstrat"
R9 = "B,C,E,D-strat,F-strat"
R5 = "C,D,E,F,D-strat,F-strat"
SG = "S-5,S-5-k1,S-20,S-50,S-conv,S-eer"

# (run, arguments, _done rows when complete, model files a scoring-only run must load (empty: trains), hours est.)
RUNS = []
for m in BASELINES:      # R1
    RUNS.append(("rv_ho_" + m, UW + ["--methods", m, "--holdout-frac", "0.3", "--id-only", "--conditions", R1,
                                     "--save-baselines", "models_ho", "--load-baselines", "models_ho"], 66, [],
                 {"hdl_full": 1.5, "amccnn_full": 0.8, "smodnn_full": 0.8, "idnet_full": 0.8}.get(m, 0.4)))
RUNS.append(("rv_ho_mldsta", UW + ML + ["--tag", "ho", "--holdout-frac", "0.3", "--id-only", "--conditions", R1,
                                         "--save-dir", "models_ho_mldsta"], 66, [], 2.0))
for m in BASELINES:      # R2, R3, R8
    RUNS.append(("rv_ctl_" + m, UW + ["--methods", m, "--conditions", R2, "--load-baselines", "models_uw"], 66,
                 ["models_uw/%s_%s_%d.pt" % (m, d, k) for d in UW_SEEDS for k in range(5)], 0.3))
RUNS.append(("rv_ctl_mldsta", UW + ML + ["--tag", "ctl", "--conditions", R2, "--load-from", "mldsta",
                                          "--save-dir", "models_uw_mldsta"], 66,
             ["models_uw_mldsta/%s_mldsta_%d.pt" % (d, s) for d, ss in UW_SEEDS.items() for s in ss], 1.5))
RUNS.append(("rv_grp_mldsta", GRP + ML + ["--tag", "grp", "--conditions", R7, "--load-from", "mldsta",      # R7
                                          "--save-dir", "models_grp_mldsta"], 48,
             ["models_grp_mldsta/%s_mldsta_%d.pt" % (d, s) for d, ss in GRP_SEEDS.items() for s in ss], 0.5))
for m in ("mccnngru", "protonet"):
    RUNS.append(("rv_grp_" + m, GRP + ["--methods", m, "--conditions", R7, "--save-baselines", "models_grp",
                                       "--load-baselines", "models_grp"], 48, [], 0.8 if m == "mccnngru" else 0.2))
for v in ("nograv", "gframe"):      # R9, UCI HAR (reference: rv_ctl_*)
    UCI5 = ["--datasets", "uci", "--subject-folds", "5", "--max-folds", "5", "--channels", v, "--conditions", R9]
    for m in ("mccnngru", "amccnn_full"):
        RUNS.append(("rv_grav_%s_uci_%s" % (v, m), UCI5 + ["--methods", m, "--save-baselines", "models_grav_" + v,
                                                           "--load-baselines", "models_grav_" + v], 30, [],
                     0.4 if m == "amccnn_full" else 0.2))
    RUNS.append(("rv_grav_%s_uci_mldsta" % v, UCI5 + ML + ["--tag", "g" + v, "--save-dir", "models_grav_mldsta"], 30,
                 [], 0.8))
for v in ("full", "nograv", "gframe"):      # R9, MotionSense (full: the reference)
    MS3 = ["--datasets", "motionsense", "--subject-folds", "3", "--max-folds", "3", "--channels", v, "--conditions", R9]
    for m in ("mccnngru", "amccnn_full"):
        RUNS.append(("rv_grav_%s_ms_%s" % (v, m), MS3 + ["--methods", m, "--save-baselines", "models_grav_" + v,
                                                         "--load-baselines", "models_grav_" + v], 24, [],
                     0.6 if m == "amccnn_full" else 0.1))
    if v == "full":
        RUNS.append(("rv_grav_full_ms_mldsta", MS3 + ML + ["--tag", "gfull", "--load-from", "mldsta",
                                                            "--save-dir", "models_grp_mldsta"], 24,
                     ["models_grp_mldsta/MotionSense_mldsta_%d.pt" % s for s in GRP_SEEDS["MotionSense"]], 0.2))
    else:
        RUNS.append(("rv_grav_%s_ms_mldsta" % v, MS3 + ML + ["--tag", "g" + v, "--save-dir", "models_grav_mldsta"], 24,
                     [], 1.2))
W19 = {"a": ["--subject-folds", "5", "--max-folds", "5"],      # R5
       "b": ["--subject-folds", "10", "--max-folds", "10", "--train-subjects", "23"],
       "c": ["--subject-folds", "10", "--max-folds", "10", "--channels", "acc4"]}
for v, extra in W19.items():
    base = ["--datasets", "wisdm19"] + extra + ["--conditions", R5]
    for m in ("mccnngru", "amccnn_full"):
        RUNS.append(("rv_w19%s_%s" % (v, m), base + ["--methods", m, "--save-baselines", "models_w19" + v,
                                                    "--load-baselines", "models_w19" + v], 51, [],
                     2.2 if m == "amccnn_full" else 0.4))
    RUNS.append(("rv_w19%s_mldsta" % v, base + ML + ["--tag", "w19" + v, "--save-dir", "models_w19rv_mldsta"], 51, [],
                 1.4))
SG1 = ["--datasets", "sgrd", "--subject-folds", "5", "--max-folds", "5", "--folds", "1", "--conditions", SG]
for m in BASELINES:      # R4
    RUNS.append(("rv_sg1_" + m, SG1 + ["--methods", m, "--save-baselines", "models_sgf1", "--load-baselines",
                                       "models_sgf1"], 78, [], 0.3))
RUNS.append(("rv_sg1_mldsta", SG1 + ML + ["--tag", "sgf1", "--save-dir", "models_sgf1_mldsta"], 78, [], 1.8))
RUNS.sort(key=lambda r: -r[4])      # longest first
PARTS = {"1": ("rv_ho_", "rv_sg1_", "rv_ctl_", "rv_grp_"), "2": ("rv_w19", "rv_grav_")}
SAVED = ["models_ho", "models_ho_mldsta", "models_grp", "models_grav_full", "models_grav_nograv", "models_grav_gframe",
         "models_grav_mldsta", "models_w19a", "models_w19b", "models_w19c", "models_w19rv_mldsta", "models_sgf1",
         "models_sgf1_mldsta"]      # trained here: zipped with the output and restored on resume


def outfile(work, run):
    return os.path.join(work, "results_audit", run + ".csv")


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
    return text.count("  loaded "), text.count("trained in") + text.count("epoch ")


def resume(work):
    """Results and trained models from an earlier session's output, when attached as an input."""
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        base = os.path.basename(root)
        if base == "results_audit":
            for f in files:
                if f.startswith("rv_") and f.endswith((".csv", ".log")):
                    src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                    if lines(src) >= lines(dst):
                        shutil.copy(src, dst)
        elif base in SAVED:      # none of these folders is in the bundle itself
            os.makedirs(os.path.join(work, base), exist_ok=True)
            for f in files:
                if f.endswith(".pt") and not os.path.exists(os.path.join(work, base, f)):
                    shutil.copy(os.path.join(root, f), os.path.join(work, base, f))
    for run, _, n, _, _ in RUNS:
        k = count(outfile(work, run))
        if k:
            print("resumed %s: %d of %d _done rows" % (run, k, n), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="", choices=["", "1", "2"], help="PARTS; empty for both")
    ap.add_argument("--only", default="", help="comma list of run names or prefixes; empty for all")
    ap.add_argument("--hours", type=float, default=11.3, help="stop and save before the 12 h session limit")
    ap.add_argument("--smoke", action="store_true", help="fold 1, 2 epochs, 3 episodes: a test of every code path")
    args = ap.parse_args()
    t0 = time.time()
    work = os.path.join(OUT, "rev")
    if os.path.abspath(HERE) != os.path.abspath(work):      # Kaggle's input is read-only
        shutil.copytree(HERE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    os.makedirs(os.path.join(work, "results_audit"), exist_ok=True)
    wanted = [w for w in args.only.split(",") if w]
    runs = [r for r in RUNS if (not wanted or any(r[0] == w or r[0].startswith(w) for w in wanted))
            and (not args.part or r[0].startswith(PARTS[args.part]))]
    missing = sorted({f for r in runs for f in r[3] if not os.path.exists(os.path.join(work, f))})
    if missing:
        raise SystemExit("%d model files missing, nothing run (a missing file would be retrained):\n  %s"
                         % (len(missing), "\n  ".join(missing[:20])))
    caches = {"sgrd": "rv_sg1_", "wisdm19": "rv_w19", "hhar": "rv_grp_", "realworld": "rv_grp_",
              "motionsense": "rv_grp_|rv_grav_"}
    for key, pre in caches.items():
        if any(r[0].startswith(p) for r in runs for p in pre.split("|")) and \
                not os.path.exists(os.path.join(work, "results_audit", "cache_%s.npz" % key)):
            raise SystemExit("results_audit/cache_%s.npz missing, nothing run" % key)
    print("all %d model files of the scoring-only runs present" % len({f for r in runs for f in r[3]}), flush=True)
    resume(work)
    import numpy, scipy, sklearn, torch
    versions = "torch %s, CUDA %s, cuDNN %s, numpy %s, scipy %s, scikit-learn %s, python %s | GPUs: %s" % (
        torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), numpy.__version__, scipy.__version__,
        sklearn.__version__, sys.version.split()[0],
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print(versions, flush=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    with open(os.path.join(work, "results_audit", "rv_environment.txt"), "w") as fh:
        fh.write(versions + "\n\n" + freeze)
    done = lambda r: count(outfile(work, r[0])) >= r[2] and not args.smoke
    todo = [r for r in runs if not done(r)]
    print("%d runs to do, about %.0f GPU-hours" % (len(todo), sum(r[4] for r in todo)), flush=True)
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
            run, extra, n, files, _ = r
            logp = os.path.join(work, "results_audit", run + ".log")
            with open(logp, "a") as log:
                log.write(versions + "\n")
                log.flush()
                cmd = [sys.executable, "strict_eval.py"] + extra + EP + (SMOKE if args.smoke else []) + \
                    ["--out", "results_audit/%s.csv" % run]
                p = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (run, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, run), flush=True)
                p.wait()
            loaded, trained = log_check(logp)
            if files:
                need = len(files) if not args.smoke else 1
                check = "CHECK: a model was trained or not loaded" if trained or loaded < need else \
                    "models loaded, nothing trained"
            else:
                check = "trained or reloaded its own models"
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows, %s" % (
                (time.time() - t0) / 3600, gpu, run, p.returncode, count(outfile(work, run)), n, check), flush=True)

    n_gpu = max(1, torch.cuda.device_count())
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(30)
        if (time.time() - t0) / 3600 > args.hours:
            print("session limit near; stopping, finished subjects and saved models are kept", flush=True)
            stop.set()
            for run, p in running.values():
                if p.poll() is None:
                    p.terminate()
            break
    for th in threads:
        th.join()
    left = [r[0] for r in runs if count(outfile(work, r[0])) < r[2]]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    zpath = os.path.join(OUT, "rev_kaggle_out%s.zip" % ("_part" + args.part if args.part else ""))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(os.path.join(work, "results_audit"))):
            if f.startswith("rv_"):
                z.write(os.path.join(work, "results_audit", f), "rev_out/results_audit/" + f)
        for d in SAVED:
            if os.path.isdir(os.path.join(work, d)):
                for f in sorted(os.listdir(os.path.join(work, d))):
                    z.write(os.path.join(work, d, f), "rev_out/%s/%s" % (d, f))
    print("wrote", zpath, flush=True)


if __name__ == "__main__":
    main()
