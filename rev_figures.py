"""Figures for the evaluation-protocol paper (review item 18, 2026-12-17), from the CSVs in results_audit.
Same data and panels as before; all text black, legends outside the panels, compact layout, each figure written
as SVG (text kept as text), PDF and PNG. Figure 1 uses the activity-matched cells (as fig_protocol_matched.py);
Figure 3's SGRD-390 panels use fold 1 from the Kaggle rerun (as rev_sgrd_supp.py). Time-halves F elsewhere, as before.

    python rev_figures.py --out "paper"

fig_per_subject_rev.pdf  per-subject accuracy of MDST-Net (bars) and MC-CNN-GRU (dots), conditions B and F
fig_spread_rev.pdf       spread over test subjects for every method, conditions B and F
fig_protocol.pdf         identification under the conventional and strict protocols (C, D, F), every method
fig_alpha.pdf            activity-aware identification: F against alpha, validation and test, per fold
fig_groups.pdf           identification within and across recording groups (reply_groups.csv)
fig_per_subject_other.pdf  per-subject view for HHAR, RealWorld, MotionSense and SGRD-390
Also prints the per-subject counts and the values quoted in the text.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reply_tables import METHODS, NAMES, RES, US, ci, load, load_core
from strict_eval import subject_folds

BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 of the dataviz reference palette
INK, MUTED, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#a9a8a3"
CHANCE = {"F": 20.0}
TITLES = {"B": "Activity recognition (B)", "F": "Identification, unseen distractors (F)"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "text.color": "black", "axes.titlecolor": "black", "legend.labelcolor": "black",
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.edgecolor": MUTED, "axes.labelcolor": "black", "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": "black", "ytick.labelcolor": "black",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})


def short(m):
    return "MDST-Net" if m == US else NAMES[m].split(" \\cite")[0].replace("Matching Net.", "Matching")


def grid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def per_subject(core, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4), gridspec_kw={"width_ratios": [30, 36]})
    facts = []
    for col, ds in enumerate(("UCI HAR", "WISDM")):
        d = core[core.dataset == ds]
        for row, c in enumerate(("B", "F")):
            ax = axes[row, col]
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc").sort_index()
            x = np.arange(len(w))
            ax.bar(x, w[US], width=0.7, color=BLUE, label="MDST-Net", zorder=2)
            ax.scatter(x, w["mccnngru"], s=14, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3,
                       label="MC-CNN-GRU")
            if c in CHANCE:
                ax.axhline(CHANCE[c], color=INK, linewidth=0.8, zorder=4, label="Chance (20%)")
            ax.set_xticks(x)
            ax.set_xticklabels([str(int(s)) for s in w.index], fontsize=5.5)
            ax.set_xlim(-0.7, len(w) - 0.3)
            ax.set_ylim(0, 100)
            ax.set_title("%s: %s" % (ds, TITLES[c]), fontsize=8, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("Accuracy (%)")
            if row == 1:
                ax.set_xlabel("Test subject")
            grid(ax)
            p = w[[US, "mccnngru"]].dropna()
            facts.append(dict(dataset=ds, cond=c, n=len(p), mldsta_higher=int((p[US] > p.mccnngru).sum()),
                              lowest=", ".join("s%d %.1f" % (s, v) for s, v in w[US].nsmallest(3).items())))
    h, l = axes[1, 0].get_legend_handles_labels()
    order = [l.index(k) for k in ("MDST-Net", "MC-CNN-GRU", "Chance (20%)")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper right", ncol=3, fontsize=8,
               bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.6, w_pad=0.6)
    save(fig, out, "fig_per_subject_rev")
    return pd.DataFrame(facts)


def spread(core, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6), sharex=True)
    rng = np.random.default_rng(0)
    facts = []
    for col, ds in enumerate(("UCI HAR", "WISDM")):
        d = core[core.dataset == ds]
        for row, c in enumerate(("B", "F")):
            ax = axes[row, col]
            w = d[d.condition == c].pivot_table(index="subject", columns="model", values="acc")
            data = [w[m].dropna().values for m in METHODS]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=MUTED, linewidth=0.7),
                            capprops=dict(color=MUTED, linewidth=0.7), boxprops=dict(linewidth=0.7, edgecolor=MUTED))
            for i, (patch, m) in enumerate(zip(bp["boxes"], METHODS)):
                patch.set_facecolor("#cde2fb" if m == US else "#ecebe8")
                patch.set_edgecolor(BLUE if m == US else MUTED)
                ax.scatter(i + 1 + rng.uniform(-0.16, 0.16, len(data[i])), data[i], s=5,
                           color=BLUE if m == US else NEUTRAL, alpha=0.8, linewidth=0, zorder=3)
            if c in CHANCE:
                ax.axhline(CHANCE[c], color=MUTED, linewidth=0.8, zorder=1)
                ax.text(len(METHODS) + 0.4, CHANCE[c] + 1.5, "chance", ha="right", va="bottom", color=INK, fontsize=7)
            ax.set_ylim(0, 100)
            ax.set_title("%s: %s" % (ds, TITLES[c]), fontsize=8, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("Accuracy (%)")
            grid(ax)
            facts.append(dict(dataset=ds, cond=c, mldsta_iqr=np.subtract(*np.percentile(w[US].dropna(), [75, 25])),
                              mldsta_min=w[US].min(), mldsta_median=w[US].median()))
    for ax in axes[1]:
        ax.set_xticks(range(1, len(METHODS) + 1))
        ax.set_xticklabels([short(m) for m in METHODS], rotation=45, ha="right", fontsize=7)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, out, "fig_spread_rev")
    return pd.DataFrame(facts)


def save(fig, out, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(out, name + "." + ext), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def protocol(core, out, ticks=None):
    """One line per method from C (seen distractors, overlapping split) through D (seen, no overlap) to F.
    ticks: the three x labels (default C, D, F; the matched-split figure passes Ds and Fs)."""
    conds = ["C", "D", "F"]
    ticks = ticks or ["C: seen,\noverlap", "D: seen,\nno overlap", "F: unseen,\nno overlap"]
    # drawn at the printed width of MDPI's text column (13.8 cm), so that no text is scaled below 8 pt
    fig, axes = plt.subplots(1, 2, figsize=(5.45, 2.9), sharey=True)
    facts = []
    for ax, ds in zip(axes, ("UCI HAR", "WISDM")):
        m = core[(core.dataset == ds) & core.condition.isin(conds)].groupby(["model", "condition"]).acc.mean().unstack()
        x = np.arange(len(conds))
        for meth in METHODS[::-1]:                       # MDST-Net drawn last, on top
            y = m.loc[meth, conds].values
            ours = meth == US
            ax.plot(x, y, color=BLUE if ours else NEUTRAL, linewidth=2.0 if ours else 0.9, zorder=3 if ours else 2,
                    marker="o", markersize=5 if ours else 3, markeredgecolor="white", markeredgewidth=0.6,
                    label="MDST-Net" if ours else None)
        ax.plot([], [], color=NEUTRAL, linewidth=0.9, marker="o", markersize=3, label="Each baseline")
        ax.axhline(20, color=INK, linewidth=0.8, zorder=1)
        ax.text(x[-1] + 0.25, 21, "chance", ha="right", va="bottom", color=INK, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.25, len(conds) - 0.75)
        ax.set_ylim(0, 100)
        ax.set_title("%s: identification, 5-way" % ds, fontsize=9, color=INK, loc="left")
        grid(ax)
        facts.append(dict(dataset=ds, **{"%s_min" % c: m[c].min() for c in conds},
                          **{"%s_max" % c: m[c].max() for c in conds}, **{"us_%s" % c: m.loc[US, c] for c in conds}))
    axes[0].set_ylabel("Accuracy (%)", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    save(fig, out, "fig_protocol")
    return pd.DataFrame(facts)


def alpha_sweep(core, out):
    """F accuracy against alpha: per-fold lines (thin), mean over subjects (bold), validation beside test."""
    test = load("act_aware.csv")
    val = pd.read_csv(os.path.join(RES, "act_aware_val.csv")).assign(acc=lambda x: x.acc * 100)
    alphas = [0, 25, 50, 75, 100]
    row = "mldsta_aa%03d_separate"
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.5), sharey=False)
    facts = []
    for j, ds in enumerate(("UCI HAR", "WISDM")):
        subjects = sorted(int(s) for s in core[core.dataset == ds].subject.unique())
        folds = subject_folds(subjects, 5)
        dv = val[(val.dataset == ds) & (val.condition == "VAL-F")]
        picks = []
        for fold in folds:          # the rule of reply_actaware.choose: best validation F, ties to the smaller alpha
            y = np.array([dv[dv.model == "%s@%d" % (row % a, min(fold))].groupby("subject").acc.last().mean()
                          for a in alphas])
            picks.append(min(a for a, v in zip(alphas, y) if np.isclose(v, np.nanmax(y))))
        for k, part in enumerate(("validation", "test")):
            ax = axes[2 * j + k]
            curves = []
            for fold, best in zip(folds, picks):
                if part == "validation":
                    y = [dv[dv.model == "%s@%d" % (row % a, min(fold))].groupby("subject").acc.last().mean() for a in alphas]
                else:
                    d = test[(test.dataset == ds) & (test.condition == "F") & test.subject.isin(fold)]
                    y = [d[d.model == row % a].acc.mean() for a in alphas]
                curves.append(y)
                ax.plot(np.array(alphas) / 100, y, color=NEUTRAL, linewidth=0.8, zorder=2)
                ax.scatter([best / 100], [y[alphas.index(best)]], s=14, color=ORANGE, edgecolor="white",
                           linewidth=0.6, zorder=4)
            if part == "test":
                d = test[(test.dataset == ds) & (test.condition == "F")]
                mean = [d[d.model == row % a].acc.mean() for a in alphas]
            else:
                mean = list(np.nanmean(np.array(curves), axis=0))
            ax.plot(np.array(alphas) / 100, mean, color=BLUE, linewidth=2.0, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xlabel(r"$\alpha$")
            ax.set_title("%s, %s" % (ds, part), fontsize=8, color=INK, loc="left")
            grid(ax)
            facts.append(dict(dataset=ds, part=part, **{"a%03d" % a: v for a, v in zip(alphas, mean)}))
    axes[0].set_ylabel("Identification accuracy, F (%)")
    axes[0].plot([], [], color=NEUTRAL, linewidth=0.8, label="One fold")
    axes[0].plot([], [], color=BLUE, linewidth=2.0, marker="o", markersize=4, label="Mean")
    axes[0].scatter([], [], s=14, color=ORANGE, label=r"$\alpha$ chosen on validation")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=7, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "fig_alpha")
    return pd.DataFrame(facts)


def groups(out):
    """XG-within and XG-cross for each method, one panel per dataset, with the gallery's chance level."""
    g = load("reply_groups.csv")
    sets = [("MotionSense", "walking trial", 5), ("HHAR", "phone model", 3), ("RealWorld", "body position", 5)]
    meths = [(US, "MDST-Net"), ("mccnngru", "MC-CNN-GRU"), ("protonet", "ProtoNet")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharey=True)
    facts = []
    for ax, (ds, group, way) in zip(axes, sets):
        x = np.arange(len(meths))
        for off, cond, color, label in ((-0.19, "XG-within", BLUE, "Same group"),
                                        (0.19, "XG-cross", ORANGE, "Different group")):
            stats = [ci(g[(g.dataset == ds) & (g.model == m) & (g.condition == cond)].acc) for m, _ in meths]
            ax.bar(x + off, [s[0] for s in stats], width=0.36, color=color, label=label, zorder=2,
                   edgecolor="white", linewidth=0.8)
            ax.errorbar(x + off, [s[0] for s in stats], yerr=[s[1] for s in stats], fmt="none", ecolor=INK,
                        elinewidth=0.7, capsize=2, zorder=3)
            facts += [dict(dataset=ds, model=m, cond=cond, mean=s[0], h=s[1], n=s[2]) for (m, _), s in zip(meths, stats)]
        ax.axhline(100 / way, color=INK, linewidth=0.8, linestyle=(0, (4, 2)), zorder=4,
                   label="Chance" if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in meths])
        ax.set_ylim(0, 100)
        ax.set_title("%s, by %s (%d-way)" % (ds, group, way), fontsize=8, color=INK, loc="left")
        grid(ax)
    axes[0].set_ylabel("Identification accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=7, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "fig_groups")
    return pd.DataFrame(facts)


def per_subject_other(out):
    """Figure 3's per-subject view for the other four datasets: bars and dots for HHAR, RealWorld and MotionSense
    (B and F), and for SGRD-390 one point per subject, MDST-Net against MC-CNN-GRU, at 5 and 50 identities."""
    g = load("reply_groups.csv")
    sets = [("HHAR", 3), ("RealWorld", 5), ("MotionSense", 5)]
    fig = plt.figure(figsize=(7.16, 6.0))
    top = fig.add_gridspec(3, 3, width_ratios=[9, 15, 24], height_ratios=[1, 1, 1.25], hspace=0.5, wspace=0.18)
    facts = []
    for row, c in enumerate(("B", "F")):
        for col, (ds, way) in enumerate(sets):
            ax = fig.add_subplot(top[row, col])
            w = g[(g.dataset == ds) & (g.condition == c)].pivot_table(index="subject", columns="model",
                                                                     values="acc").sort_index()
            x = np.arange(len(w))
            ax.bar(x, w[US], width=0.7, color=BLUE, label="MDST-Net", zorder=2)
            ax.scatter(x, w["mccnngru"], s=14, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3,
                       label="MC-CNN-GRU")
            if c == "F":
                ax.axhline(100 / way, color=INK, linewidth=0.8, zorder=4, label="Chance")
            ax.set_xticks(x)
            ax.set_xticklabels([str(int(s)) for s in w.index], fontsize=5.5)
            ax.set_xlim(-0.7, len(w) - 0.3)
            ax.set_ylim(0, 100)
            title = TITLES[c] if c == "B" else "Identification (F, %d-way)" % way
            ax.set_title("%s: %s" % (ds, title), fontsize=7.5, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("Accuracy (%)")
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel("Test subject")
            grid(ax)
            p = w[[US, "mccnngru"]].dropna()
            facts.append(dict(dataset=ds, cond=c, n=len(p), mldsta_higher=int((p[US] > p.mccnngru).sum()),
                              lowest=", ".join("s%d %.1f" % (s, v) for s, v in w[US].nsmallest(2).items())))
            if row == 1 and col == 0:
                handles = ax.get_legend_handles_labels()
    s = sgrd_kaggle().assign(acc=lambda x: x.acc * 100)
    bottom = top[2, :].subgridspec(1, 2, wspace=0.75)
    for k, (c, label) in enumerate((("S-5", "5-way"), ("S-50", "50-way"))):
        ax = fig.add_subplot(bottom[0, k])
        w = s[s.condition == c].pivot_table(index="subject", columns="model", values="acc")[[US, "mccnngru"]].dropna()
        lo = 5 * np.floor(min(w.min().min(), 100) / 5)
        ax.plot([lo, 100], [lo, 100], color=MUTED, linewidth=0.8, zorder=1)
        ax.scatter(w["mccnngru"], w[US], s=7, color=BLUE, alpha=0.55, linewidth=0, zorder=2)
        higher = int((w[US] > w["mccnngru"]).sum())
        lower, tied = int((w[US] < w["mccnngru"]).sum()), int((w[US] == w["mccnngru"]).sum())
        ax.text(1.04, 0.0, "MDST-Net higher: %d\nMC-CNN-GRU higher: %d\ntied: %d" % (higher, lower, tied),
            transform=ax.transAxes, va="bottom", ha="left",
            fontsize=7, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_xlim(lo, 100.5)
        ax.set_ylim(lo, 100.5)
        ax.set_aspect("equal")
        ax.set_xlabel("MC-CNN-GRU accuracy (%)")
        ax.set_ylabel("MDST-Net accuracy (%)")
        ax.set_title("SGRD-390: identification, %s (%s)" % (label, c), fontsize=7.5, color=INK, loc="left")
        grid(ax)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        facts.append(dict(dataset="SGRD-390", cond=c, n=len(w), mldsta_higher=higher, lowest="lower %d tied %d" % (lower, tied)))
    h, l = handles
    order = [l.index(k) for k in ("MDST-Net", "MC-CNN-GRU", "Chance")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper right", ncol=3, fontsize=8,
               bbox_to_anchor=(0.99, 1.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.07)
    save(fig, out, "fig_per_subject_other")
    plt.close(fig)
    return pd.DataFrame(facts)


def sgrd_kaggle():
    """sgrd_all.csv with fold 1 replaced by the Kaggle rerun (rv_sg1_* runs), as in rev_sgrd_supp.py."""
    import io
    from contextlib import redirect_stdout
    import rev_analysis as RA
    with redirect_stdout(io.StringIO()):
        a, done = RA.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev_kaggle_results"))
        a = RA.add_folds(a, done)
    k = a[a.run.str.startswith("rv_sg1_")].copy()
    k["model"] = k.model.replace({"mldsta": "mldsta_separate"})
    rep = pd.read_csv(os.path.join(RES, "sgrd_all.csv"))
    return pd.concat([rep[rep.fold != 1], k.assign(fold=1, acc=k.acc / 100)[rep.columns]], ignore_index=True)


def protocol_matched(out):
    """Figure 1 with the activity-matched cells, as fig_protocol_matched.py."""
    from e2x2_tables import ORDER
    s = pd.read_csv(os.path.join(RES, "strat_decomp.csv"))
    s = s[s.dataset.isin(["UCI HAR", "WISDM"])]
    model = {name: METHODS[i] for i, name in enumerate(ORDER)}
    rows = [dict(dataset=x.dataset, model=model[x.method], condition=c, acc=x[c], subject=0)
            for _, x in s.iterrows() for c in ("C", "D", "F")]
    return protocol(pd.DataFrame(rows), out, ticks=["C: seen,\noverlap", "D$_s$: seen,\nno overlap",
                                                    "F$_s$: unseen,\nno overlap"])


def protocol_halves(out):
    """Figure 1 with the pre-specified time-halves cells (C, D, F from e2x2_decomp.csv)."""
    from e2x2_tables import ORDER
    s = pd.read_csv(os.path.join(RES, "e2x2_decomp.csv"))
    s = s[s.dataset.isin(["UCI HAR", "WISDM"])]
    model = {name: METHODS[i] for i, name in enumerate(ORDER)}
    rows = [dict(dataset=x.dataset, model=model[x.method], condition=c, acc=x[c], subject=0)
            for _, x in s.iterrows() for c in ("C", "D", "F")]
    return protocol(pd.DataFrame(rows), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of figures to make: per_subject,spread,protocol,alpha,groups")
    args = ap.parse_args()
    core = load_core()
    pd.set_option("display.width", 200)
    want = set(args.only.split(",")) if args.only else {"per_subject", "spread", "protocol", "alpha", "groups",
                                                         "per_subject_other"}
    os.makedirs(args.out, exist_ok=True)
    for name, fn in (("per_subject", per_subject), ("spread", spread), ("alpha", alpha_sweep)):
        if name in want:
            print(fn(core, args.out).round(1).to_string())
    if "protocol" in want:
        print(protocol_matched(args.out).round(1).to_string())
    if "protocol_halves" in want:
        print(protocol_halves(args.out).round(1).to_string())
    if "groups" in want:
        print(groups(args.out).round(1).to_string())
    if "per_subject_other" in want:
        print(per_subject_other(args.out).round(1).to_string())
