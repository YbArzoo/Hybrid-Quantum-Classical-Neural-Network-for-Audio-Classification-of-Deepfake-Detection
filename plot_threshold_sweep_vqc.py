import os, argparse, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_curve

def normpath(p): import os; return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))
MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--eer_thr", type=float, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p = df["prob_spoof"].astype(float).to_numpy()

thr = np.linspace(0,1,401)
acc = [accuracy_score(y, p>=t) for t in thr]
f1  = [f1_score(y, p>=t) for t in thr]
fpr, tpr, t = roc_curve(y, p)
idx = int(np.argmin(np.abs(tpr - (1 - fpr))))  # EER index from ROC
thr_eer_emp = float(t[idx])

plt.figure()
plt.plot(thr, acc, label="ACC")
plt.plot(thr, f1, label="F1")
plt.axvline(0.5, color='k', linestyle='--', linewidth=1, label="0.5")
plt.axvline(args.eer_thr, color='r', linestyle='--', linewidth=1, label=f"EER saved={args.eer_thr:.3f}")
plt.axvline(thr_eer_emp, color='g', linestyle=':', linewidth=1, label=f"EER empirical={thr_eer_emp:.3f}")
plt.xlabel("Threshold"); plt.ylabel("Score")
plt.title("VQC Threshold Sweep (ACC & F1)")
plt.legend(); plt.tight_layout()
plt.savefig(args.out, dpi=200)
print(json.dumps({"saved": args.out, "eer_saved": args.eer_thr, "eer_empirical": thr_eer_emp}, indent=2))
