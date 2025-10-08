# plot_ablation_qdenoiser.py
import os, argparse, json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

def normpath(p):  # normalize for join/merge
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

def load_scores(scores_csv, manifest_csv):
    df_s = pd.read_csv(scores_csv);  df_s["k"] = df_s["file"].map(normpath)
    df_m = pd.read_csv(manifest_csv); df_m["k"] = df_m["path"].map(normpath)
    df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
    y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
    p = df["prob_spoof"].astype(float).to_numpy()
    return y, p

def metrics(y, p):
    auc = float(roc_auc_score(y, p))
    y05 = (p >= 0.5).astype(int)
    acc = float(accuracy_score(y, y05))
    f1  = float(f1_score(y, y05))
    fpr, tpr, thr = roc_curve(y, p)
    idx = int(np.argmin(np.abs(tpr - (1 - fpr))))
    eer = float(0.5 * (fpr[idx] + (1 - tpr[idx])))
    return {"AUC": auc, "ACC@0.5": acc, "F1@0.5": f1, "EER": eer}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_off", required=True)
    ap.add_argument("--scores_on",  required=True)
    ap.add_argument("--manifest",   required=True)
    ap.add_argument("--inferpack",  required=True)  # not used for metrics, kept for provenance
    ap.add_argument("--out",        required=True)
    args = ap.parse_args()

    y_off, p_off = load_scores(args.scores_off, args.manifest)
    y_on,  p_on  = load_scores(args.scores_on,  args.manifest)

    m_off = metrics(y_off, p_off)
    m_on  = metrics(y_on,  p_on)

    # --- Plot ---
    labels = ["AUC", "ACC@0.5", "F1@0.5", "EER (↓)"]
    off_vals = [m_off["AUC"], m_off["ACC@0.5"], m_off["F1@0.5"], m_off["EER"]]
    on_vals  = [m_on["AUC"],  m_on["ACC@0.5"],  m_on["F1@0.5"],  m_on["EER"]]

    x = np.arange(len(labels))
    w = 0.36

    plt.figure(figsize=(8.6,4.6))
    b1 = plt.bar(x - w/2, off_vals, width=w, label="QDENOISER=OFF")
    b2 = plt.bar(x + w/2, on_vals,  width=w, label="QDENOISER=ON")
    for bars in (b1,b2):
        for b in bars:
            v = b.get_height()
            plt.text(b.get_x()+b.get_width()/2, v + (0.005 if b.get_y()==0 else 0),
                     f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(x, labels)
    plt.ylim(0, 1.02)
    plt.ylabel("Score")
    plt.title("Quantum Pre-Denoiser Ablation (SpoofCeleb dev)")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=220)

    print(json.dumps({
        "saved": args.out,
        "off": m_off,
        "on":  m_on
    }, indent=2))

if __name__ == "__main__":
    main()
