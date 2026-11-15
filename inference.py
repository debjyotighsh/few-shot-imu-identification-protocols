"""The paper's inferential rule after the change of 2026-11-12 (evaluation_protocol.md, "Change of inferential basis").

A difference is established when the mixed model (fold random intercept, t with folds - 1 df, Holm over the family)
gives p < 0.05 and the Bayesian correlated t-test on fold means does not decide practical equivalence (ROPE +-1
point); practically equivalent when that test's P(equivalent) > 0.95. The Wilcoxon-plus-folds rule is descriptive.
"""
import numpy as np
import pandas as pd

import sensitivity_stats as S

DAGGER, DDAGGER, EQUIV = r"$^{\dagger}$", r"$^{\ddagger}$", r"$^{\approx}$"


def fold_tests(diff, fold):
    """diff: per-subject differences; fold: their folds. Mixed-model mean and p, Bayesian probabilities."""
    g = pd.DataFrame(dict(d=np.asarray(diff, float), fold=np.asarray(fold)))
    mu, _, _, p, _ = S.mixed(g)
    pb, pe, pw = S.bayes(g)
    return dict(mixed_mu=mu, mixed_p=p, p_better=pb, p_equiv=pe, p_worse=pw)


def holm_mixed(r, family_cols):
    """Holm over the mixed-model p values within each family (rows sharing family_cols)."""
    import reply_tables as R
    r = r.copy()
    r["mixed_holm"] = np.nan
    for _, idx in r.groupby(family_cols).groups.items():
        r.loc[idx, "mixed_holm"] = R.holm(r.loc[idx, "mixed_p"].fillna(1.0)).values
    return r


def verdict(mixed_holm, mixed_mu, p_equiv):
    """'ahead' (positive difference established), 'behind', 'equivalent' or ''."""
    if p_equiv > S.DECIDE:
        return "equivalent"
    if mixed_holm < 0.05:
        return "ahead" if mixed_mu > 0 else "behind"
    return ""


def mark(v):
    return {"ahead": DAGGER, "behind": DDAGGER, "equivalent": EQUIV}.get(v, "")
