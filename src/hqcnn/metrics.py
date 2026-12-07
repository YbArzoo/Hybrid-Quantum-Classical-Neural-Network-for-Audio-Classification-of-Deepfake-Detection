"""Detection metrics. Labels: 1 = spoof is the positive class; higher score = more spoof."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s, return_threshold=False):
    """Equal error rate: mean of FPR and FNR at the ROC point where |FNR - FPR| is smallest.

    Keeps every ROC point: the audit's version used roc_curve's default drop_intermediate=True,
    which can skip the crossing (<= 0.08 pp on the Phase 1 sets, but badly wrong on sparse ROCs).
    return_threshold: also return the score threshold there (predict spoof when score >= it); take it
    from dev and reuse it on eval.
    """
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    e = float((fpr[i] + fnr[i]) / 2)
    return (e, float(thr[i])) if return_threshold else e


def summary(y, s, pred=None):
    """AUC, EER and (if predictions are given) accuracy, as plain floats."""
    out = {"auc": float(roc_auc_score(y, s)), "eer": eer(y, s), "n": int(len(y))}
    if pred is not None:
        out["acc"] = float(np.mean(np.asarray(pred) == np.asarray(y)))
    return out
