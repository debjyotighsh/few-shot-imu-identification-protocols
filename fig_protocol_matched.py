"""Figure 2 with the activity-matched cells: C (condition-E run), Ds and Fs (stratified run), method means from
results_audit\\strat_decomp.csv, drawn by reply_figures.protocol (evaluation_protocol.md, "Matched splits become
primary").

    python fig_protocol_matched.py --out "paper"
"""
import argparse
import os

import pandas as pd

import reply_figures as F
import reply_tables as R
from e2x2_tables import ORDER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = pd.read_csv(os.path.join(R.RES, "strat_decomp.csv"))
    s = s[s.dataset.isin(["UCI HAR", "WISDM"])]
    model = {name: R.METHODS[i] for i, name in enumerate(ORDER)}
    rows = [dict(dataset=x.dataset, model=model[x.method], condition=c, acc=x[c], subject=0)
            for _, x in s.iterrows() for c in ("C", "D", "F")]
    facts = F.protocol(pd.DataFrame(rows), a.out, ticks=["C: seen,\noverlap", "D$_s$: seen,\nno overlap",
                                                         "F$_s$: unseen,\nno overlap"])
    print(facts.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
