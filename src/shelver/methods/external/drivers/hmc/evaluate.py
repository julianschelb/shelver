"""The threshold grid and the F1 of the evaluation of the paper (as in shelver.evaluation.metrics)."""
THRESHOLDS = sorted(set([round(0.01 * i, 2) for i in range(1, 100)]
                        + [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3]))


def f1(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r
