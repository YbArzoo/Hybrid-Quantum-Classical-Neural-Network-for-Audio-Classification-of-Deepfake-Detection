import os, argparse, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import brier_score_loss, roc_auc_score

def normpath(p): import os; return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))
MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p = df["prob_spoof"].astype(float).to_numpy()

brier = brier_score_loss(y, p); auc = roc_auc_score(y, p)

fig = plt.figure()
CalibrationDisplay.from_predictions(y, p, n_bins=10)
plt.title(f"VQC Calibration (Brier={brier:.3f}, AUC={auc:.3f})")
plt.tight_layout()
plt.savefig(args.out, dpi=200); print(json.dumps({"saved": args.out}, indent=2))
