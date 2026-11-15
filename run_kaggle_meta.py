"""Meta-learning study on Kaggle's GPU T4 x2 (evaluation_protocol.md, "Meta-learning study").

Ten runs on UCI HAR and WISDM, 5 subject folds, identification (F) only, each with its own result file
results_audit/meta_<tag>.csv:

  - six supervised identification encoders (sup<loss><lr>), trained and saved, nothing scored;
  - fomaml, first-order MAML, trained, then scored on the adaptation grid;
  - reported and steps0, the saved fold models in models_in/, scored on the adaptation grid;
  - suptuned, per fold the supervised encoder with the best validation F, scored on the adaptation grid;
    it waits until all six supervised runs are finished.

Two workers, one per GPU, take the next run whose prerequisites are finished. Every run uses --resume-partial and
saves its fold models, so a session that hits the time limit loses at most the fold in progress: attach this
notebook's output to the next session and run again. Prints row counts only, never scores.

    python run_kaggle_meta.py                 # every run except steps0, which runs on the laptop
    python run_kaggle_meta.py --only fomaml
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
GRID = "0.003,0.01,0.03;0,1,5,10,20"
COMMON = ["--methods", "mldsta", "--subject-folds", "5", "--max-folds", "5", "--episodes", "100",
          "--val-episodes", "50", "--rules", "separate", "--conditions", "F", "--pretrain-batch", "128",
          "--log-training", "--resume-partial"]
MODELS = ["--save-dir", "results_audit/meta_models"]
SCORE = ["--score-val", "--adapt-grid", GRID]
SUP = [("supce1e3", "ce", "0.001"), ("supce3e4", "ce", "0.0003"), ("supce3e3", "ce", "0.003"),
       ("suparc1e3", "arc", "0.001"), ("suparc3e4", "arc", "0.0003"), ("suparc3e3", "arc", "0.003")]
# (tag, extra arguments, prerequisites); every run covers uci,wisdm and is complete at 66 _done rows
RUNS = [(t, ["--id-only", "--train-only", "--gait-training", "sup", "--sup-loss", loss, "--gait-lr", lr] + MODELS, [])
        for t, loss, lr in SUP] + [
    ("fomaml", ["--id-only", "--gait-training", "fomaml"] + MODELS + SCORE, []),
    ("reported", ["--load-from", "mldsta", "--save-dir", "models_in"] + SCORE, []),
    ("steps0", ["--load-from", "steps0", "--save-dir", "models_in"] + SCORE, []),
    ("suptuned", ["--choose-tags", ",".join(t for t, _, _ in SUP)] + MODELS + SCORE, [t for t, _, _ in SUP]),
]
WANT = 66
LAPTOP = {"steps0"}      # run on the laptop instead (evaluation_protocol.md); here only when named in --only


def command(tag, extra):
    return [sys.executable, "strict_eval.py", "--datasets", "uci,wisdm"] + COMMON + extra + [
        "--tag", tag, "--out", "results_audit/meta_%s.csv" % tag]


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
        if os.path.basename(root) == "results_audit" and "models_in" not in root:
            for f in files:
                src, dst = os.path.join(root, f), os.path.join(work, "results_audit", f)
                if f.startswith("meta_") and f.endswith((".csv", ".log")) and lines(src) >= lines(dst):
                    shutil.copy(src, dst)
        if os.path.basename(root) == "meta_models":
            os.makedirs(os.path.join(work, "results_audit", "meta_models"), exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(root, f), os.path.join(work, "results_audit", "meta_models", f))
    for tag, _, _ in RUNS:
        n = count(os.path.join(work, "results_audit", "meta_%s.csv" % tag))
        if n:
            print("resumed %s: %d of %d _done rows" % (tag, n, WANT), flush=True)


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
    done = lambda t: count(os.path.join(work, "results_audit", "meta_%s.csv" % t)) >= WANT
    chosen = lambda t: t in wanted if wanted else t not in LAPTOP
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
            tag, extra, _ = r
            with open(os.path.join(work, "results_audit", "meta_%s.log" % tag), "a") as log:
                log.write(versions + "\n")
                log.flush()
                p = subprocess.Popen(command(tag, extra), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (tag, p)
                print("%.1f h: GPU %d started %s" % ((time.time() - t0) / 3600, gpu, tag), flush=True)
                p.wait()
            print("%.1f h: GPU %d finished %s, exit %s, %d of %d _done rows" % (
                (time.time() - t0) / 3600, gpu, tag, p.returncode,
                count(os.path.join(work, "results_audit", "meta_%s.csv" % tag)), WANT), flush=True)
            if p.returncode != 0 and not stop.is_set():      # don't let a failed prerequisite hold the queue forever
                with lock:
                    todo[:] = [x for x in todo if tag not in x[2]]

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
    left = [t for t, _, _ in RUNS if chosen(t) and not done(t)]
    print("runs not finished: %s" % (", ".join(left) or "none"), flush=True)
    with zipfile.ZipFile(os.path.join(OUT, "meta_kaggle_out.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(os.path.join(work, "results_audit")):
            for f in files:
                if f.startswith("meta_") or os.path.basename(root) == "meta_models":
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, work).replace(os.sep, "/"))
    print("wrote", os.path.join(OUT, "meta_kaggle_out.zip"), flush=True)


if __name__ == "__main__":
    main()
