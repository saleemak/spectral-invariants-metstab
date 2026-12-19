"""Nested forward feature selection.

Selection runs greedily inside inner group-splits of each outer training fold;
the selected subset is scored only on the untouched outer test fold. Running
selection on the outer partitions instead inflates subset performance by about
0.06 Spearman (Section 4.6).
"""
import numpy as np
from evaluate import fit_score
from splits import group_split


def nested_forward(X_base, X_pool, y, groups, outer_train, outer_test,
                   pool_names, max_k=6, seed=0):
    """Return the selected feature indices and the outer-fold score at each k."""
    inner = [group_split(groups[outer_train], seed=seed + i) for i in (0, 1)]
    chosen, scores = [], []
    remaining = list(range(X_pool.shape[1]))

    for _ in range(max_k):
        best, best_j = -np.inf, None
        for j in remaining:
            cols = chosen + [j]
            s = np.mean([
                fit_score(np.hstack([X_base[outer_train][tr], X_pool[outer_train][tr][:, cols]]),
                          y[outer_train][tr],
                          np.hstack([X_base[outer_train][te], X_pool[outer_train][te][:, cols]]),
                          y[outer_train][te])
                for tr, te in inner])
            if s > best:
                best, best_j = s, j
        chosen.append(best_j)
        remaining.remove(best_j)
        scores.append(fit_score(
            np.hstack([X_base[outer_train], X_pool[outer_train][:, chosen]]), y[outer_train],
            np.hstack([X_base[outer_test], X_pool[outer_test][:, chosen]]), y[outer_test]))

    return [pool_names[j] for j in chosen], scores
