# eval_baselines_from_arrays.py
import os, json, argparse, numpy as np, joblib
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--featdir", required=True)     # v5 feature dir
ap.add_argument("--out", required=True)         # metrics json path
args = ap.parse_args()

Ztr = np.load(os.path.join(args.featdir,'Z_train_vqc.npy'))
ytr = np.load(os.path.join(args.featdir,'y_train.npy'))
Zdv = np.load(os.path.join(args.featdir,'Z_dev_vqc.npy'))
ydv = np.load(os.path.join(args.featdir,'y_dev.npy'))

pack = joblib.load(os.path.join(args.featdir,"classical_baselines.joblib"))
sc, log, svm_cal = pack["scaler"], pack["logreg"], pack["svm_cal"]

Zdv1 = sc.transform(Zdv)

def metrics(proba, y):
    auc = float(roc_auc_score(y, proba))
    acc05 = float(accuracy_score(y, proba >= 0.5))
    f105 = float(f1_score(y, proba >= 0.5))
    fpr, tpr, thr = roc_curve(y, proba)
    idx = int(np.argmin(np.abs(tpr - (1 - fpr))))
    eer = float(0.5 * (fpr[idx] + (1 - tpr[idx])))
    return {"AUC": auc, "ACC@0.5": acc05, "F1@0.5": f105, "EER": eer}

proba_log = log.predict_proba(Zdv1)[:,1]
proba_svm = svm_cal.predict_proba(Zdv1)[:,1]

res = {
    "dev_n": int(len(ydv)),
    "logreg": metrics(proba_log, ydv),
    "svm_platt": metrics(proba_svm, ydv),
}

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)

print(json.dumps(res, indent=2))
