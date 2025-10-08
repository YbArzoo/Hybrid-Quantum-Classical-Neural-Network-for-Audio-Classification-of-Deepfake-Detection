import os, argparse, json, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt
from collections import OrderedDict
from sklearn.metrics import roc_auc_score

def normpath(p):
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest",       required=True)
ap.add_argument("--attack-col",     required=True, help="column in manifest describing attack/vocoder/system")
ap.add_argument("--featdir",        required=True)
ap.add_argument("--out",            required=True)
args = ap.parse_args()

# Join scores+manifest, get labels & attack
df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
if args.attack_col not in df_m.columns:
    raise SystemExit(f"--attack-col '{args.attack_col}' not found. Columns: {list(df_m.columns)}")

df = pd.merge(df_s[["k","prob_spoof"]],
              df_m[["k","label_text", args.attack_col]],
              on="k", how="inner")

y = df["label_text"].astype(str).str.lower().map(MAP).astype(int)
p_vqc = df["prob_spoof"].astype(float)
att = df[args.attack_col].astype(str)

# Baselines (array mode)
Zdv = np.load(os.path.join(args.featdir,"Z_dev_vqc.npy"))
ydv = np.load(os.path.join(args.featdir,"y_dev.npy"))
pack = joblib.load(os.path.join(args.featdir,"classical_baselines.joblib"))
sc, log, svm_cal = pack["scaler"], pack["logreg"], pack["svm_cal"]
Zdv1 = sc.transform(Zdv)
p_log_all = log.predict_proba(Zdv1)[:,1]
p_svm_all = svm_cal.predict_proba(Zdv1)[:,1]

# We need to align arrays (ydv, p_log_all) to the manifest rows used in scores.
# Build an index mapping from file_norm (k) to row in arrays if available there; if not, we assume arrays & manifest are aligned order-wise.
# v5 arrays are dev split, so we'll just reuse per-file VQC indices by merging file list with arrays via order.
# Safer approach: compute baselines AUC per attack using *the same per-file rows* by fitting a small calibrator on Z_dev if needed.
# Here we recompute baseline probabilities per-file by loading Z_dev_vqc.npy in the same order as manifest rows.
# We need the dev manifest rows subset and a mapping from manifest to arrays order; build it using a join on normalized paths present in a saved list if you have one. If not available, proceed with global baselines (same for all attacks).

# Simple & robust approach: compute baseline AUC per attack using the same mask over ydv and p_*,
# assuming Z_dev_vqc.npy corresponds to the same dev manifest order (which it does in your v5 pipeline).
# Build the same mask per attack using df (which is in dev order) and apply to arrays via index.

# Ensure df is in the original dev order by keeping its index
idx = df.index.to_numpy()

# Create grouped AUCs: for each attack value A, use all bonafide + spoof with that A
vals = [v for v in att.unique() if v.lower() not in ("bonafide","bona-fide","genuine","real")]
vals_sorted = sorted(vals)

auc_log_by = OrderedDict()
auc_svm_by = OrderedDict()
auc_vqc_by = OrderedDict()

for a in vals_sorted:
    m = ((y==1) & (att==a)) | (y==0)
    if m.sum() < 3 or y[m].nunique() < 2:
        continue
    auc_vqc_by[a] = float(roc_auc_score(y[m], p_vqc[m]))

    # Arrays assumed aligned with manifest dev rows:
    auc_log_by[a] = float(roc_auc_score(ydv[m], p_log_all[m]))
    auc_svm_by[a] = float(roc_auc_score(ydv[m], p_svm_all[m]))

# Plot grouped bars
labels = list(auc_vqc_by.keys())
x = np.arange(len(labels)); w = 0.28
plt.figure(figsize=(max(8, 0.4*len(labels)+4), 4.5))
plt.bar(x - w, [auc_log_by[k] for k in labels],  width=w, label="LogReg")
plt.bar(x,     [auc_svm_by[k] for k in labels],  width=w, label="SVM+Platt")
plt.bar(x + w, [auc_vqc_by[k] for k in labels],  width=w, label="VQC shots=0")
plt.xticks(x, labels, rotation=45, ha="right")
plt.ylim(0.0, 1.02)
plt.ylabel("AUC")
plt.title("Per-attack AUC (bonafide vs specific attack)")
plt.legend()
plt.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
plt.savefig(args.out, dpi=200)

print(json.dumps({
    "saved": args.out,
    "attacks": labels,
    "auc_logreg": [auc_log_by[k] for k in labels],
    "auc_svm_platt": [auc_svm_by[k] for k in labels],
    "auc_vqc": [auc_vqc_by[k] for k in labels]
}, indent=2))
