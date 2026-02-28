# plot_roc_compare_v5.py
import os, argparse, json, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

def normpath(p): import os; return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))
MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--featdir", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

# VQC (per-file scores)
df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
y_vqc = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p_vqc = df["prob_spoof"].astype(float).to_numpy()
fpr_vqc, tpr_vqc, _ = roc_curve(y_vqc, p_vqc); auc_vqc = roc_auc_score(y_vqc, p_vqc)

# Baselines (array mode)
Zdv = np.load(os.path.join(args.featdir,"Z_dev_vqc.npy"))
ydv = np.load(os.path.join(args.featdir,"y_dev.npy"))
pack = joblib.load(os.path.join(args.featdir,"classical_baselines.joblib"))
sc, log, svm_cal = pack["scaler"], pack["logreg"], pack["svm_cal"]
Zdv1 = sc.transform(Zdv)

p_log = log.predict_proba(Zdv1)[:,1]
fpr_log, tpr_log, _ = roc_curve(ydv, p_log); auc_log = roc_auc_score(ydv, p_log)

p_svm = svm_cal.predict_proba(Zdv1)[:,1]
fpr_svm, tpr_svm, _ = roc_curve(ydv, p_svm); auc_svm = roc_auc_score(ydv, p_svm)

plt.figure()
plt.plot(fpr_log, tpr_log, label=f"LogReg (AUC={auc_log:.3f})")
plt.plot(fpr_svm, tpr_svm, label=f"SVM+Platt (AUC={auc_svm:.3f})")
plt.plot(fpr_vqc, tpr_vqc, label=f"VQC shots=0 (AUC={auc_vqc:.3f})")
plt.plot([0,1],[0,1], '--', linewidth=1, label="Chance")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Comparison on SpoofCeleb (dev)")
plt.legend(); plt.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
plt.savefig(args.out, dpi=200)
print(json.dumps({"saved": args.out, "auc":{"logreg":float(auc_log),"svm":float(auc_svm),"vqc":float(auc_vqc)}}, indent=2))
