# plot_eval.py
import os, json, argparse, numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

def norm(p):
    import os
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--label-col", default="label_text")
ap.add_argument("--inferpack", required=True)
ap.add_argument("--tag", default="vqc_shots0_v5")
ap.add_argument("--outdir", required=True)
args = ap.parse_args()

os.makedirs(args.outdir, exist_ok=True)

# Load & merge
df_s = pd.read_csv(args.scores); df_s["k"] = df_s["file"].map(norm)
df_m = pd.read_csv(args.manifest); df_m["k"] = df_m["path"].map(norm)

df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k", args.label_col]], on="k", how="inner")
MAP = {"bonafide":0, "bona-fide":0, "genuine":0, "real":0, "spoof":1, "spoofed":1, "fake":1}
y = df[args.label_col].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p = df["prob_spoof"].astype(float).to_numpy()

# AUC & ROC
fpr,tpr,thr = roc_curve(y,p); auc = roc_auc_score(y,p)

plt.figure()
plt.plot(fpr, tpr, label=f"{args.tag} (AUC={auc:.3f})")
plt.plot([0,1],[0,1],'--',linewidth=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, f"roc_{args.tag}.png")); plt.close()

# DET (requires scipy; otherwise skip gracefully)
try:
    from scipy.stats import norm as _norm
    plt.figure()
    eps = 1e-12
    plt.plot(_norm.ppf(fpr+eps), _norm.ppf(1-tpr+eps))
    plt.xlabel("norm.ppf(FPR)")
    plt.ylabel("norm.ppf(FNR)")
    plt.title(f"DET Curve: {args.tag}")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, f"det_{args.tag}.png")); plt.close()
except Exception as e:
    with open(os.path.join(args.outdir, f"det_{args.tag}.txt"), "w") as f:
        f.write(f"DET skipped (scipy not available): {e}\n")

# Load EER threshold from pack
pack = joblib.load(args.inferpack)
thr_eer = float(pack.get("thr_eer", 0.5))

# Confusion matrices @0.5 and @EER
for name, th in [("05",0.5), ("eer",thr_eer)]:
    yhat = (p >= th).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0,1])  # [[TN,FP],[FN,TP]]
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Bona","Spoof"]); ax.set_yticklabels(["Bona","Spoof"])
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center')
    ax.set_title(f"Confusion @ {name} (thr={th:.3f})")
    plt.colorbar(im); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, f"cm_{name}_{args.tag}.png")); plt.close()

# Histograms
plt.figure()
plt.hist(p[y==0], bins=40, alpha=0.6, label="Bona")
plt.hist(p[y==1], bins=40, alpha=0.6, label="Spoof")
plt.xlabel("P(spoof)")
plt.ylabel("Count")
plt.title(f"Score histogram: {args.tag}")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, f"hist_{args.tag}.png")); plt.close()

print(json.dumps({"n": int(len(p)), "auc": float(auc), "thr_eer": thr_eer}, indent=2))
