# plot_compare_on_off.py
import os, argparse, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

def normpath(p): return os.path.normcase(os.path.normpath(str(p)))

ap = argparse.ArgumentParser()
ap.add_argument("--scores_off", required=True)
ap.add_argument("--scores_on",  required=True)
ap.add_argument("--manifest",   required=True)
ap.add_argument("--out_prefix", required=True)
args = ap.parse_args()

# load & merge helper
def load(scores_csv, manifest_csv):
    df_s = pd.read_csv(scores_csv); df_s["k"] = df_s["file"].map(normpath)
    df_m = pd.read_csv(manifest_csv); df_m["k"] = df_m["path"].map(normpath)
    df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
    y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
    p = df["prob_spoof"].astype(float).to_numpy()
    return y, p, len(df)

y_off, p_off, n_off = load(args.scores_off, args.manifest)
y_on,  p_on,  n_on  = load(args.scores_on,  args.manifest)

# ROC
fpr_off, tpr_off, _ = roc_curve(y_off, p_off)
fpr_on,  tpr_on,  _ = roc_curve(y_on,  p_on)
auc_off = auc(fpr_off, tpr_off)
auc_on  = auc(fpr_on,  tpr_on)

plt.figure(figsize=(5.5,4.5))
plt.plot(fpr_off, tpr_off, label=f"OFF (AUC={auc_off:.3f})")
plt.plot(fpr_on,  tpr_on,  label=f"ON  (AUC={auc_on:.3f})")
plt.plot([0,1],[0,1],"--",lw=1)
plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("ROC: Denoiser ON vs OFF (dev)")
plt.legend(); plt.tight_layout()
roc_png = args.out_prefix + "_roc_onoff.png"
plt.savefig(roc_png, dpi=200)

# PR
prec_off, rec_off, _ = precision_recall_curve(y_off, p_off)
prec_on,  rec_on,  _ = precision_recall_curve(y_on,  p_on)
ap_off = average_precision_score(y_off, p_off)
ap_on  = average_precision_score(y_on,  p_on)

plt.figure(figsize=(5.5,4.5))
plt.plot(rec_off, prec_off, label=f"OFF (AP={ap_off:.3f})")
plt.plot(rec_on,  prec_on,  label=f"ON  (AP={ap_on:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("PR: Denoiser ON vs OFF (dev)")
plt.legend(); plt.tight_layout()
pr_png = args.out_prefix + "_pr_onoff.png"
plt.savefig(pr_png, dpi=200)

print(json.dumps({
  "saved": {"roc": roc_png, "pr": pr_png},
  "n_dev": {"off": int(n_off), "on": int(n_on)},
  "AUC":   {"off": float(auc_off), "on": float(auc_on)},
  "AP":    {"off": float(ap_off),  "on": float(ap_on)}
}, indent=2))
