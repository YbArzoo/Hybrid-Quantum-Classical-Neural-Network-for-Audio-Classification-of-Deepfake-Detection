"""Detection metrics. Labels: 1 = spoof is the positive class; higher score = more spoof."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s):
    """Equal error rate, as in the audit: FPR at the ROC point where |FNR - FPR| is smallest."""
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float(fpr[i])


def summary(y, s, pred=None):
    """AUC, EER and (if predictions are given) accuracy, as plain floats."""
    out = {"auc": float(roc_auc_score(y, s)), "eer": eer(y, s), "n": int(len(y))}
    if pred is not None:
        out["acc"] = float(np.mean(np.asarray(pred) == np.asarray(y)))
    return out
