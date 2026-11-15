"""SGRD-390 folds on Kaggle's GPU T4 x2, one fold per GPU (evaluation_protocol.md, "Folds on Kaggle"): folds 3
and 5 in session 1, folds 2 and 4 in session 2 ("Folds 2 and 4 moved to Kaggle").

The same strict_eval.py command as run_sgrd.ps1, plus --folds and --pretrain-batch 128, which keeps ML-DSTA's
pre-training batch at the laptop's value (configure_backend picks 256 on a 16 GB card). Each fold writes its own
file, results_audit/sgrd_k<fold>.csv. Rows are written after every (subject, condition), and with --resume-partial
a run that hits the session limit loses only the condition it was scoring: attach this notebook's output to a new
session and run again, and the saved models are loaded and only what is missing is scored. Prints row counts only,
never scores.

    python run_kaggle.py --folds 2,4      # folds 2 and 4
    python run_kaggle.py --folds 4        # one fold, on GPU 0
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

METHODS = ("mldsta,mccnngru,wisnet,hdl_full,blstm,amccnn_full,cnnlstm,deepconvlstm,idnet_full,smodnn_full,"
           "protonet,matching_full")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "out")


def command(fold):
    return [sys.executable, "strict_eval.py", "--datasets", "sgrd", "--methods", METHODS, "--subject-folds", "5",
            "--max-folds", "5", "--folds", str(fold), "--episodes", "100", "--rules", "separate",
            "--conditions", "S-5,S-5-k1,S-20,S-50,S-conv,S-eer", "--pretrain-batch", "128", "--resume-partial",
            "--save-baselines", "results_audit/baselines_sgrd", "--load-baselines", "results_audit/baselines_sgrd",
            "--save-dir", "results_audit/mldsta_sgrd", "--out", "results_audit/sgrd_k%d.csv" % fold]


def count(path, done=True):
    """_done rows, or with done=False every result row."""
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for line in fh if (",_done," in line) == done and line.startswith("SGRD"))


def resume(work):
    """Copy result files and models from an earlier session's output, when one is attached as input."""
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if os.path.basename(root) == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("sgrd_k") and f.endswith(".csv") and \
                        count(src) + count(src, False) > count(dst) + count(dst, False):
                    shutil.copy(src, dst)
                    print("resumed %s: %d _done rows, %d other rows" % (f, count(dst), count(dst, False)), flush=True)
        if os.path.basename(root) in ("baselines_sgrd", "mldsta_sgrd"):
            os.makedirs(os.path.join(work, "results_audit", os.path.basename(root)), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", os.path.basename(root), f))
                print("resumed model", os.path.basename(root) + "/" + f, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="2,4")
    ap.add_argument("--hours", type=float, default=11.3, help="stop and save before Kaggle's 12 h session limit")
    args = ap.parse_args()
    t0 = time.time()
    work = os.path.join(OUT, "mldsta")
    if os.path.abspath(HERE) != os.path.abspath(work):      # Kaggle's input is read-only
        shutil.copytree(HERE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    resume(work)
    import numpy, scipy, sklearn, torch
    versions = "torch %s, CUDA %s, numpy %s, scipy %s, scikit-learn %s, python %s | GPUs: %s" % (
        torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__, sklearn.__version__,
        sys.version.split()[0], [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    print(versions, flush=True)
    folds = [int(f) for f in args.folds.split(",")]
    procs = {}
    for gpu, fold in enumerate(folds):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % max(1, torch.cuda.device_count())), PYTHONUNBUFFERED="1")
        log = open(os.path.join(work, "results_audit", "sgrd_k%d.log" % fold), "a")
        log.write(versions + "\n")
        log.flush()
        procs[fold] = (subprocess.Popen(command(fold), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        print("fold %d started on GPU %d" % (fold, gpu), flush=True)
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(60)
        hours = (time.time() - t0) / 3600
        if int(hours * 60) % 30 == 0:
            print("%.1f h: " % hours + ", ".join("fold %d %d of 936 _done, %d rows" % (f, count(os.path.join(
                work, "results_audit", "sgrd_k%d.csv" % f)), count(os.path.join(
                work, "results_audit", "sgrd_k%d.csv" % f), False)) for f in folds), flush=True)
        if hours > args.hours:
            print("session limit near; stopping, finished methods are kept", flush=True)
            for p, _ in procs.values():
                p.terminate()
            break
    for fold, (p, log) in procs.items():
        p.wait()
        log.close()
        print("fold %d: exit %s, %d of 936 _done rows" % (fold, p.returncode, count(
            os.path.join(work, "results_audit", "sgrd_k%d.csv" % fold))), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "sgrd_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(work, "results_audit", "sgrd_k*")) + \
                glob.glob(os.path.join(work, "results_audit", "*_sgrd", "*")):
            z.write(f, os.path.relpath(f, work))
    print("wrote", os.path.join(OUT, "sgrd_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
