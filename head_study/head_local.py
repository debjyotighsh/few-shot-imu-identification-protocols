"""K3 of evaluation_protocol.md ("Review points 13-17 of 2026-12-23"): three heads on the saved fold models.
    python head_local.py embed sg|uw                 embeddings of the 8 baselines, one file per fold and method (GPU)
    python head_local.py score sg|uw FOLD [SMOKE]    validation choice of lambda, then the test subjects (CPU)
Episodes come from strict_eval's own functions and seeds and are shared by all methods and heads."""
import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    if sys.argv[1] == "score":
        os.environ[v] = "1"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import strict_eval as SE
BASE = ["mccnngru", "wisnet", "hdl_full", "blstm", "amccnn_full", "cnnlstm", "deepconvlstm", "smodnn_full"]
OUT = os.path.join("..", "results_audit", "head_local"); EMB = os.path.join(OUT, "emb"); os.makedirs(EMB, exist_ok=True)
GRID = [0.5 * 10.0 ** e for e in (-3, -2, -1, 0, 1, 2, 3)]
NV = 20


class Skip(BaseException):
    pass


def embed(part):
    rec, now = [], {}
    f0, l0, e0 = SE._supervised_fold, SE.load_models, SE.RB.embed

    def load(*a):
        m = l0(*a)
        assert m is not None, "no saved model, nothing is trained here"
        return m

    def emb(*a, **k):
        rec.append(e0(*a, **k)); return rec[-1]

    def std(s, y, dyn, tests, T, *a, **k):
        now.update(s=s, y=y, dyn=dyn, group=np.zeros(len(s), int)); raise Skip

    def sgr(s, group, tests, T, *a, **k):
        now.update(s=s, y=np.zeros(len(s), int), dyn=np.ones(len(s), bool), group=group); raise Skip

    def fold(ds, name, tests, T, V, args, emit, seed, dev, fold_key=0):
        rec.clear(); now.clear()
        try:
            f0(ds, name, tests, T, V, args, emit, seed, dev, fold_key)
        except Skip:
            pass
        assert len(rec) == (1 if part == "sg" else 2)
        z = dict(z_id=rec[0]) if part == "sg" else dict(z_id=rec[0], z_act=rec[1])
        np.savez(os.path.join(EMB, "%s_%s_%d.npz" % (ds.name.replace(" ", ""), name, fold_key)), tests=list(tests), T=T, V=V, **now, **z)
    SE.supervised_fold, SE.load_models, SE.RB.embed, SE.run_standard, SE.run_sgrd = fold, load, emb, std, sgr
    runs = [("sgrd", "1", "../rev_kaggle_results/part1/rev_out/models_sgf1"), ("sgrd", "2,3,4,5", "models_sg")] if part == "sg" \
        else [("uci,wisdm", "", "models_uw")]
    for d, fo, m in runs:
        sys.argv = ["strict_eval.py", "--datasets", d, "--methods", ",".join(BASE), "--subject-folds", "5", "--load-baselines", m,
                    "--out", os.path.join(OUT, "tmp_embed_%s_%s.csv" % (part, fo[:1])), "--conditions",
                    "S-5,S-5-k1,S-50,S-conv" if part == "sg" else "B,C"] + (["--folds", fo] if fo else [])
        SE.main()


def ridge(zs, sl, zq, lams):
    zs, zq = zs.astype(np.float64), zq.astype(np.float64); Y = np.eye(sl.max() + 1)[sl]
    if len(zs) >= zs.shape[1]:
        w, U = np.linalg.eigh(zs.T @ zs); A, B = zq @ U, U.T @ (zs.T @ Y)
    else:
        w, U = np.linalg.eigh(zs @ zs.T); A, B = (zq @ zs.T) @ U, U.T @ Y
    return [((A / (w + l)) @ B).argmax(1) for l in lams]


def score(part, fold, smoke):
    t0 = time.time(); rng_ = lambda t: np.random.default_rng(SE.episode_seed(t)); rows, lamrows = [], []
    for ds in (["SGRD-390"] if part == "sg" else ["UCIHAR", "WISDM"]):
        E = {b: dict(np.load(os.path.join(EMB, "%s_%s_%d.npz" % (ds, b, fold - 1)))) for b in BASE}
        D = E[BASE[0]]; s, y, dyn, group = D["s"], D["y"], D["dyn"], D["group"]
        assert all((E[b]["s"] == s).all() and (E[b]["tests"] == D["tests"]).all() and (E[b]["V"] == D["V"]).all() for b in BASE)
        tests, T, V = [[int(x) for x in D[k]] for k in ("tests", "T", "V")]
        assert not (set(tests) & set(T + V)) and not (set(T) & set(V))

        def makers(t, U, val):
            """condition -> (task, episode maker), with strict_eval's own rules for who is scored."""
            m = {}
            if part == "sg":
                en, qu = group == 0, group == 1
                if ((s == t) & en).sum() < 15 or ((s == t) & qu).sum() < 10:
                    return m
                ok = [d for d in U if ((s == d) & en).sum() >= 15 and ((s == d) & qu).sum() >= 10]
                for c, n, k in (("S-5", 5, 15), ("S-5-k1", 5, 1), ("S-50", 50, 15)):
                    if len(ok) >= n - 1:
                        m[c] = ("id", lambda r, n=n, k=k: SE.cross_episode(s, en, qu, t, ok, r, k=k, q=10, n=n))
                if not val and (s == t).sum() >= 52:
                    m["S-conv"] = ("id", lambda r: SE.gait_episode(s, dyn, t, T, r, False))
                return m
            pools = SE.act_pools(s, y, t)
            if len(pools) >= 2:
                for c, k in (("B", 5), ("H-har-k1", 1)):
                    m[c] = ("act", lambda r, k=k: SE.act_episode(pools, r, True, k))
            if ((s == t) & dyn).sum() < 52:
                return m
            C = [("F", True, U, 15, None), ("H-gait-k1", True, U, 1, None)]
            if not val:
                C += [("C", False, T, 15, None), ("D", True, T, 15, None), ("E", False, U, 15, None), ("D-strat", True, T, 15, y),
                      ("F-strat", True, U, 15, y), ("H-gait-k1-strat", True, U, 1, y)]
            for c, ch, di, k, st in C:
                m[c] = ("id", lambda r, ch=ch, di=di, k=k, st=st: SE.gait_episode(s, dyn, t, di, r, ch, k, strata=st))
            return m

        acc = {}      # validation: (task, method) -> {condition: [accuracy per lambda, per episode]}
        for v in (V[:3] if smoke else V):
            for c, (task, mk) in makers(v, [o for o in V if o != v], True).items():
                r = rng_(v)
                for _ in range(2 if smoke else NV):
                    si, sl, qi, ql = mk(r)
                    for b in BASE:
                        z = E[b]["z_" + task]
                        acc.setdefault((task, b), {}).setdefault((c, v), []).append([(p == ql).mean() for p in ridge(z[si], sl, z[qi], GRID)])
        lam = {}
        for (task, b), d in acc.items():
            per = {}
            for (c, v), a in d.items():
                per.setdefault(c, []).append(np.mean(a, 0))
            m = np.mean([np.mean(a, 0) for a in per.values()], 0); best = np.where(m >= m.max() - 1e-12)[0]
            i = best[np.abs(best - 3).argmin()]; lam[(task, b)] = GRID[i]
            lamrows.append(dict(dataset=ds, fold=fold, task=task, model=b, lam=GRID[i], edge=i in (0, 6), n_val=len(V),
                                **{"val_%g" % g: x for g, x in zip(GRID, m)}))
        tv = time.time() - t0
        for t in (tests[:2] if smoke else tests):
            for c, (task, mk) in makers(t, [o for o in tests if o != t], False).items():
                r = rng_(t); a = {(b, h): [] for b in BASE for h in ("ridge", "cos", "tuned")}; n = 5 if smoke else 100
                for _ in range(n):
                    si, sl, qi, ql = mk(r)
                    for b in BASE:
                        z = E[b]["z_" + task]; p5, pt = ridge(z[si], sl, z[qi], [0.5, lam[(task, b)]])
                        for h, p in (("ridge", p5), ("tuned", pt), ("cos", SE.P.score_episode(z[si], sl, z[qi], "proto"))):
                            a[(b, h)].append((p == ql).mean())
                rows += [dict(dataset={"UCIHAR": "UCI HAR"}.get(ds, ds), subject=t, fold=fold, model=b, head=h, condition=c,
                              acc=100 * np.mean(x), episodes=n) for (b, h), x in a.items()]
        print(ds, "fold", fold, "V", len(V), "val %.0fs, total %.0fs" % (tv, time.time() - t0), "rows", len(rows), flush=True)
    tag = "%s_%d%s" % (part, fold, "_smoke" if smoke else "")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "scores_%s.csv" % tag), index=False)
    pd.DataFrame(lamrows).to_csv(os.path.join(OUT, "lambda_%s.csv" % tag), index=False)


if __name__ == "__main__":
    if sys.argv[1] == "embed":
        embed(sys.argv[2])
    else:
        score(sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4)
