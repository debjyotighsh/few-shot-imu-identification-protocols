"""Friedman + pairwise Wilcoxon signed-rank tests over the per-fold accuracies.

Reads the CSVs written by run_baselines.py plus a CSV of ML-DSTA per-fold accuracies with
the same columns (model,dataset,task,fold,subject,acc,...). Folds are matched on
(dataset, task, fold), so every method is compared on the identical held-out subjects.

    python stats_tests.py --results results/UCI_HAR_perfold.csv results/WISDM_perfold.csv \
                          --proposed results/mldsta_perfold.csv --correction holm

Prints Friedman chi-square and p, then each pairwise Wilcoxon p with the Holm- (or
Bonferroni-) adjusted threshold, the median paired difference and the matched-pairs
rank-biserial effect size.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon


# Column layouts we accept. The baseline runner writes long format; the ML-DSTA training
# script writes one wide row per fold, so wide files are converted on the fly.
_WIDE = {"HAR": {"acc": "act_acc", "f1": "act_f1",
                 "precision": "act_prec", "recall": "act_rec"},
         "GAIT-UI": {"acc": "gait_acc", "f1": "gait_f1",
                     "precision": "gait_prec", "recall": "gait_rec"}}


def _dataset_from_name(path):
    stem = os.path.basename(path).lower()
    if "wisdm" in stem:
        return "WISDM"
    if "uci" in stem:
        return "UCI HAR"
    return os.path.splitext(os.path.basename(path))[0]


def _wide_to_long(reader, path, model_name):
    """Converts a per-fold wide CSV (act_acc/gait_acc/... columns) to long rows."""
    dataset = _dataset_from_name(path)
    rows = []
    for fold, r in enumerate(reader):
        for task, cols in _WIDE.items():
            if not r.get(cols["acc"], "").strip():
                continue
            rows.append({"model": model_name, "dataset": dataset, "task": task,
                         "fold": int(r.get("fold", fold)),
                         "subject": r.get("subject", ""),
                         "acc": float(r[cols["acc"]]),
                         "f1": float(r[cols["f1"]]) if r.get(cols["f1"], "").strip() else float("nan"),
                         "precision": float(r[cols["precision"]]) if r.get(cols["precision"], "").strip() else float("nan"),
                         "recall": float(r[cols["recall"]]) if r.get(cols["recall"], "").strip() else float("nan")})
    return rows


def read(paths, model_name="ML-DSTA"):
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            if "acc" in fields:                              # long format
                for r in reader:
                    r["acc"] = float(r["acc"])
                    r["fold"] = int(r["fold"])
                    rows.append(r)
            elif "act_acc" in fields or "gait_acc" in fields:   # wide format
                rows += _wide_to_long(reader, p, model_name)
            else:
                raise ValueError(
                    "%s has columns %s - expected either a long file with an 'acc' column "
                    "or a wide file with 'act_acc'/'gait_acc'." % (p, fields))
    return rows


def holm(pvals, alpha=0.05):
    """Holm step-down: returns (adjusted p, reject) preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj, adj < alpha


def rank_biserial(x, y):
    """Matched-pairs rank-biserial correlation: +1 means x wins every pair."""
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    total = ranks.sum()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--proposed", nargs="+", default=[], help="ML-DSTA per-fold CSV(s)")
    ap.add_argument("--proposed-name", default="ML-DSTA")
    ap.add_argument("--correction", choices=["holm", "bonferroni"], default="holm")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default="table7_significance.csv",
                    help="CSV written in the layout of Table 7")
    args = ap.parse_args()

    rows = read(args.results) + read(args.proposed, args.proposed_name)
    # Key folds on subject id when every row has one - subject is the stable identifier,
    # fold index is only meaningful if both runs enumerated subjects in the same order.
    use_subject = all(str(r.get("subject", "")).strip() for r in rows)
    table = defaultdict(dict)                  # (dataset, task) -> method -> {key: acc}
    for r in rows:
        key = str(r["subject"]).strip() if use_subject else r["fold"]
        table[(r["dataset"], r["task"])].setdefault(r["model"], {})[key] = r["acc"]
    if not use_subject:
        print("note: matching folds on fold index (subject column missing somewhere)")

    pending = []
    friedman = {}                     # (dataset, task) -> (chi2, p, k, n)
    for (dset, task), methods in sorted(table.items()):
        prop = next((m for m in methods if args.proposed_name.lower() in m.lower()), None)
        if prop is None:
            print("skip %s/%s: no %s rows" % (dset, task, args.proposed_name))
            continue
        others = [m for m in methods if m != prop]
        common = sorted(set.intersection(*[set(methods[m]) for m in methods]),
                        key=lambda v: (len(str(v)), str(v)))
        if len(common) < 6:
            print("skip %s/%s: only %d matched folds" % (dset, task, len(common)))
            continue

        vec = {m: np.array([methods[m][f] for f in common]) for m in methods}
        chi2, p_f = friedmanchisquare(*[vec[m] for m in [prop] + others])
        k = len(others) + 1
        friedman[(dset, task)] = (float(chi2), float(p_f), k, len(common))
        print("\n%s / %s   n = %d matched folds, k = %d methods" % (dset, task, len(common), k))
        print("  Friedman chi2(%d) = %.2f, p = %.3g%s"
              % (k - 1, chi2, p_f, "" if p_f < args.alpha else
                 "   [omnibus not significant - do not interpret the pairwise tests below]"))
        for m in others:
            stat, p = wilcoxon(vec[prop], vec[m], zero_method="pratt",
                               alternative="two-sided", method="approx")
            pending.append({"dataset": dset, "task": task, "baseline": m, "p": float(p),
                            "median_diff": float(np.median(vec[prop] - vec[m])),
                            "effect": rank_biserial(vec[prop], vec[m])})

    ps = [c["p"] for c in pending]
    if args.correction == "holm":
        adj, rej = holm(ps, args.alpha)
    else:
        adj = np.minimum(np.array(ps) * len(ps), 1.0)
        rej = adj < args.alpha

    print("\n" + "=" * 92)
    print("Pairwise Wilcoxon signed-rank vs %s  (%s correction, family size %d, alpha %.3f)"
          % (args.proposed_name, args.correction, len(ps), args.alpha))
    print("=" * 92)
    print("%-10s %-9s %-12s %11s %11s %12s %9s %5s"
          % ("dataset", "task", "baseline", "p", "p (adj)", "median diff", "effect", "sig"))
    for c, a, r in zip(pending, adj, rej):
        print("%-10s %-9s %-12s %11.3g %11.3g %11.2f%% %9.3f %5s"
              % (c["dataset"], c["task"], c["baseline"], c["p"], a,
                 100 * c["median_diff"], c["effect"], "yes" if r else "no"))
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "task", "friedman_chi2", "friedman_df", "friedman_p",
                    "n_folds", "baseline", "wilcoxon_p", "p_holm", "median_diff_pct",
                    "rank_biserial", "favours", "significant"])
        for c, a, rj in zip(pending, adj, rej):
            chi2, p_f, k, n = friedman.get((c["dataset"], c["task"]), (float("nan"),) * 4)
            favours = (args.proposed_name if c["median_diff"] > 0
                       else (c["baseline"] if c["median_diff"] < 0 else "tie"))
            w.writerow([c["dataset"], c["task"], round(chi2, 2), (k - 1) if k == k else "",
                        "%.3g" % p_f, n, c["baseline"], "%.3g" % c["p"], "%.3g" % a,
                        round(100 * c["median_diff"], 2), round(c["effect"], 3),
                        favours, "Yes" if rj else "No"])
    print("\nwrote %s" % args.out)

    losses = [c for c, rj in zip(pending, rej) if rj and c["median_diff"] < 0]
    if losses:
        print("\nWARNING: %d significant comparison(s) favour the BASELINE, not %s:"
              % (len(losses), args.proposed_name))
        for c in losses:
            print("    %s / %s vs %s  (median %.2f%%, effect %.3f)"
                  % (c["dataset"], c["task"], c["baseline"],
                     100 * c["median_diff"], c["effect"]))
        print("  Check that both sides came from complete, comparably trained runs "
              "before reporting these.")

    print("\nEffect size is the matched-pairs rank-biserial correlation "
          "(+1 = proposed wins every fold, -1 = baseline wins every fold).")
    print("Note: LOSO folds share most of their training data, so paired differences are "
          "not fully independent;\nreport this alongside the p-values.")


if __name__ == "__main__":
    main()
