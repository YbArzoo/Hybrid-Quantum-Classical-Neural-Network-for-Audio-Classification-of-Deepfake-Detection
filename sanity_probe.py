# sanity_probe.py
import os, numpy as np, joblib
from sklearn.metrics import roc_auc_score

OUT = r"E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v4"

Zdv = np.load(os.path.join(OUT,'Z_dev_vqc.npy'))
ydv = np.load(os.path.join(OUT,'y_dev.npy'))
pack = joblib.load(os.path.join(OUT,"vqc_compact_inferpack.joblib"))

Zdv1 = pack["scaler_l1"].transform(Zdv)[:, pack["keep_idx"]]
Zdv2 = pack["scaler_2"].transform(Zdv1)

proba = pack["clf"].predict_proba(Zdv2)
classes = pack["clf"].classes_              # e.g., array([0, 1])
i1 = 1                                      # column index we used earlier
p1 = proba[:, i1]                           # what you currently treat as "prob_spoof"

auc_p1   = roc_auc_score(ydv, p1)
auc_flip = roc_auc_score(ydv, 1.0 - p1)

print("classes_ =", classes)
print("AUC(using column 1)   =", auc_p1)
print("AUC(using 1 - column1)=", auc_flip)
