import os, argparse, json, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

def normpath(p): import os; return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))
MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--featdir", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

# VQC
df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
y_vqc = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p_vqc = df["prob_spoof"].astype(float).to_numpy()
prec_vqc, rec_vqc, _ = precision_recall_curve(y_vqc, p_vqc); ap_vqc = average_precision_score(y_vqc, p_vqc)

# Baselines
Zdv = np.load(os.path.join(args.featdir,"Z_dev_vqc.npy"))
ydv = np.load(os.path.join(args.featdir,"y_dev.npy"))
pack = joblib.load(os.path.join(args.featdir,"classical_baselines.joblib"))
sc, log, svm_cal = pack["scaler"], pack["logreg"], pack["svm_cal"]
Zdv1 = sc.transform(Zdv)

p_log = log.predict_proba(Zdv1)[:,1]; prec_log, rec_log, _ = precision_recall_curve(ydv, p_log); ap_log = average_precision_score(ydv, p_log)
p_svm = svm_cal.predict_proba(Zdv1)[:,1]; prec_svm, rec_svm, _ = precision_recall_curve(ydv, p_svm); ap_svm = average_precision_score(ydv, p_svm)

plt.figure()
plt.plot(rec_log, prec_log, label=f"LogReg (AP={ap_log:.3f})")
plt.plot(rec_svm, prec_svm, label=f"SVM+Platt (AP={ap_svm:.3f})")
plt.plot(rec_vqc, prec_vqc, label=f"VQC shots=0 (AP={ap_vqc:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision–Recall on SpoofCeleb (dev)")
plt.legend(); plt.tight_layout()
plt.savefig(args.out, dpi=200)
print(json.dumps({"saved": args.out}, indent=2))

