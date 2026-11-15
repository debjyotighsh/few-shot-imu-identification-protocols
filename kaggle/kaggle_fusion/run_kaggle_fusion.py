"""Fusion study on Kaggle's GPU T4 x2 (evaluation_protocol.md, "Fusion study: is DSTIM needed?").

Seventeen ML-DSTA runs on UCI HAR and WISDM, 5 subject folds, 100 episodes, conditions B and F, each with its own
result file results_audit/fusion_<tag>.csv. Two workers, one per GPU, take the next unfinished run from one queue,
longest first. Every run uses --resume-partial and saves its fold models, so a session that hits the time limit
loses at most the fold in progress: attach this notebook's output to the next session and run again; finished runs
are skipped and finished folds are reloaded. Prints row counts only, never scores.

    python run_kaggle_fusion.py                 # every run
    python run_kaggle_fusion.py --only gated,film
"""
import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(HERE, "out")
COMMON = ["--methods", "mldsta", "--subject-folds", "5", "--max-folds", "5", "--episodes", "100", "--rules", "separate",
          "--conditions", "B,F", "--pretrain-batch", "128", "--log-training", "--resume-partial",
          "--save-dir", "results_audit/fusion_models"]
# (tag, extra arguments, datasets, expected _done rows); later options override COMMON's
RUNS = [
    ("fullseed1", ["--variant", "full", "--train-seed-offset", "1"], "uci,wisdm", 66),
    ("fullseed2", ["--variant", "full", "--train-seed-offset", "2"], "uci,wisdm", 66),
    ("concatseed1", ["--variant", "concat", "--train-seed-offset", "1"], "uci,wisdm", 66),
    ("concatseed2", ["--variant", "concat", "--train-seed-offset", "2"], "uci,wisdm", 66),
    ("concatmlp", ["--variant", "concatmlp"], "uci,wisdm", 66),
    ("noblend", ["--variant", "noblend"], "uci,wisdm", 66),
    ("noattn", ["--variant", "noattn"], "uci,wisdm", 66),
    ("nomult", ["--variant", "nomult"], "uci,wisdm", 66),
    ("film", ["--variant", "film"], "uci,wisdm", 66),
    ("gated", ["--variant", "gated"], "uci,wisdm", 66),
    ("nocons", ["--variant", "full", "--consistency-weight", "0"], "uci,wisdm", 66),
    ("temporal", ["--variant", "temporal"], "uci,wisdm", 66),
    ("steps0", ["--variant", "full", "--inner-steps", "0"], "uci,wisdm", 66),
    ("shared", ["--variant", "full", "--shared-encoder", "--rules", "shared"], "uci,wisdm", 66),
    ("sup", ["--methods", "mldsta_sup"], "uci,wisdm", 66),
    ("nograv", ["--variant", "full", "--no-gravity"], "uci", 30),
    ("spectral", ["--variant", "spectral"], "uci,wisdm", 66),
]


def command(tag, extra, datasets):
    return [sys.executable, "strict_eval.py", "--datasets", datasets] + COMMON + extra + [
        "--tag", tag, "--out", "results_audit/fusion_%s.csv" % tag]


def count(path, done=True):
    """_done rows, or with done=False every result row."""
    if not os.path.exists(path):
        return 0
    with open(path) as fh:
        return sum(1 for line in fh if (",_done," in line) == done and not line.startswith("dataset"))


def resume(work):
    """Copy result files, logs and fold models from an earlier session's output, when one is attached as input."""
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if os.path.basename(root) == "results_audit":
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("fusion_") and f.endswith((".csv", ".log")) and \
                        count(src) + count(src, False) >= count(dst) + count(dst, False):
                    shutil.copy(src, dst)
        if os.path.basename(root) == "fusion_models":
            os.makedirs(os.path.join(work, "results_audit", "fusion_models"), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", "fusion_models", f))
    for tag, _, _, want in RUNS:
        n = count(os.path.join(work, "results_audit", "fusion_%s.csv" % tag))
        if n:
            print("resumed %s: %d of %d _done rows" % (tag, n, want), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of run tags; empty for all")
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
    jobs = queue.Queue()
    for tag, extra, ds, want in RUNS:
        if (not wanted or tag in wanted) and count(os.path.join(work, "results_audit", "fusion_%s.csv" % tag)) < want:
            jobs.put((tag, extra, ds, want))
    print("%d runs to do" % jobs.qsize(), flush=True)
    stop = threading.Event()
    running = {}

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        while not stop.is_set():
            try:
                tag, extra, ds, want = jobs.get_nowait()
            except queue.Empty:
                return
            with open(os.path.join(work, "results_audit", "fusion_%s.log" % tag), "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(tag, extra, ds), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (tag, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, tag), flush=True)
                p.wait()
            n = count(os.path.join(work, "results_audit", "fusion_%s.csv" % tag))
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows" % (
                (time.time() - t0) / 3600, gpu, tag, p.returncode, n, want), flush=True)

    n_gpu = max(1, torch.cuda.device_count())
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(60)
        if (time.time() - t0) / 3600 > args.hours:
            print("session limit near; stopping, finished folds are kept", flush=True)
            stop.set()
            for tag, p in running.values():
                if p.poll() is None:
                    p.terminate()
            break
    for th in threads:
        th.join()
    left = [t for t, _, _, w in RUNS if (not wanted or t in wanted)
            and count(os.path.join(work, "results_audit", "fusion_%s.csv" % t)) < w]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "fusion_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(os.path.join(work, "results_audit")):
            for f in files:
                if f.startswith("fusion_") or os.path.basename(root) == "fusion_models":
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, work).replace(os.sep, "/"))
    print("wrote", os.path.join(OUT, "fusion_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
