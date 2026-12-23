"""Environment effects for the protocol paper (review point 25, 2026-12-23): one row per comparison of the same
configuration and training seed run twice. Only existing result files are read.
Writes results_audit/rev_environment.csv."""
import glob, os
import numpy as np, pandas as pd
from strict_eval import subject_folds
R = "results_audit/"
def show(name, a, b):
    k = ["subject", "condition"]
    m = a.merge(b, on=k, suffixes=("_a", "_b")).dropna(); m["d"] = 100 * (m.acc_b - m.acc_a)
    g = m.groupby("condition").d
    print("%-46s n=%d conds=%s identical %d/%d  max|mean| %.2f  max|subject| %.2f" % (name, m.subject.nunique(), sorted(m.condition.unique()),
          (m.d.abs() < 1e-6).sum(), len(m), g.mean().abs().max(), m.d.abs().max()))
    return dict(name=name, n=m.subject.nunique(), identical=int((m.d.abs() < 1e-6).sum()), cells=len(m), max_mean=g.mean().abs().max(), max_subject=m.d.abs().max())
rows = []
b = pd.read_csv(R + "sgrd_all.csv"); fold = {s: i + 1 for i, f in enumerate(subject_folds(np.arange(1, 391), 5)) for s in f}
fs = [f for f in glob.glob(R + "kaggle_newmodel/results_audit/nm_*.csv") if not f.endswith("_prf.csv") and "val" not in f]
print([os.path.basename(f) for f in fs])
n = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in fs])
n = n[n.condition != "_done"]; print(n.groupby(["file", "dataset"]).model.unique().to_string())
n.to_pickle(os.environ["TEMP"] + "/nm.pkl")
PAIRS = {"MDST-Net": ("mldsta_separate", "nm_sg_mldsta_s0.csv"), "MC-CNN-GRU": ("mccnngru", "nm_sg_c0_s0.csv"), "AMC-CNN": ("amccnn_full", "nm_sg_amc_s0.csv")}
K = pd.concat([pd.read_csv(f) for f in glob.glob("rev_kaggle_results/part1/rev_out/results_audit/rv_sg1_*.csv") if "prf" not in f])
for name, (m, f) in PAIRS.items():
    C = n[n.file == f]
    A = b[(b.model == m) & b.condition.isin(["S-5", "S-5-k1"])]
    rows.append(show(name + " retrained, Kaggle-Kaggle, folds 2-5", A[A.subject.map(fold) > 1], C[C.subject.map(fold) > 1]))
    rows.append(show(name + " retrained, laptop-Kaggle, fold 1", A[A.subject.map(fold) == 1], C[C.subject.map(fold) == 1]))
    k = K[K.model.str.startswith({"MDST-Net": "mldsta"}.get(name, m)) & K.condition.isin(["S-5", "S-5-k1"])]
    if len(k): rows.append(show(name + " retrained, Kaggle-Kaggle, fold 1", k, C[C.subject.map(fold) == 1]))
pd.DataFrame(rows).to_csv(R + "rev_environment.csv", index=False)
