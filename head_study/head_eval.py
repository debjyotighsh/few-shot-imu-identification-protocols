"""strict_eval.py with the supervised baselines' ridge head replaced by the cosine nearest-prototype head.

Head study (evaluation_protocol.md, "Cosine-prototype head for the supervised baselines"). Nothing else changes:
the same code (hash-identical copies of kaggle_strat/), the same saved fold models, folds, episodes and seeds.
protocol.score_episode already offers head="proto" (cosine similarity to the mean support embedding of each
identity); this wrapper routes every head="ridge" call to it. IDNet's one-class SVMs, ProtoNet, Matching
Networks and MDST-Net do not use score_episode and are not run here.

Usage: python head_eval.py <strict_eval arguments>
"""
import sys

import protocol as P

_score = P.score_episode


def proto_episode(z_s, y_s, z_q, head="ridge", lam=0.5):
    return _score(z_s, y_s, z_q, "proto" if head == "ridge" else head, lam)


P.score_episode = proto_episode

if __name__ == "__main__":
    import strict_eval
    sys.argv[0] = "strict_eval.py"
    strict_eval.main()
