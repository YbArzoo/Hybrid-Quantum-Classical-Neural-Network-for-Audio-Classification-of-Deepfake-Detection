import os, argparse, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score

def normpath(p):
    import os
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

ap = argparse.ArgumentParser()
ap.add_argument("--scores_vqc_csv", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--eer_thr", type=float, required=True, help="EER threshold (use value from dev_metrics_vqc.json)")
args = ap.parse_args()

# Load & join
df_s = pd.read_csv(args.scores_vqc_csv); df_s["k"] = df_s["file"].map(normpath)
df_m = pd.read_csv(args.manifest);        df_m["k"] = df_m["path"].map(normpath)
df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")

y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
p = df["prob_spoof"].astype(float).to_numpy()

def make_cm(thr, tag):
    yhat = (p >= thr).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0,1])
    acc = float(accuracy_score(y, yhat))
    f1  = float(f1_score(y, yhat))
    disp = ConfusionMatrixDisplay(cm, display_labels=["bonafide(0)","spoof(1)"])
    plt.figure()
    disp.plot(values_format="d", cmap=None, colorbar=False)
    plt.title(f"VQC Confusion Matrix @ thr={thr:.3f}  (ACC={acc:.3f}, F1={f1:.3f})")
    plt.tight_layout()
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, f"cm_{tag}_vqc_v5.png")
    plt.savefig(out, dpi=200)
    plt.close()
    return out, acc, f1, cm.tolist()

out1, acc1, f11, cm1 = make_cm(0.5, "05")
out2, acc2, f12, cm2 = make_cm(args.eer_thr, "eer")

print(json.dumps({
    "saved": [out1, out2],
    "acc@0.5": acc1, "f1@0.5": f11, "cm@0.5": cm1,
    "acc@eer": acc2, "f1@eer": f12, "cm@eer": cm2
}, indent=2))
