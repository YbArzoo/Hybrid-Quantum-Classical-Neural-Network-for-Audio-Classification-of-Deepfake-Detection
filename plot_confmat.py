# plot_confmat.py
import os, argparse, json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

def normpath(p):
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

def load_pairs(scores_csv, manifest_csv):
    ds = pd.read_csv(scores_csv);  ds["k"] = ds["file"].map(normpath)
    dm = pd.read_csv(manifest_csv); dm["k"] = dm["path"].map(normpath)
    df = pd.merge(ds[["k","prob_spoof"]], dm[["k","label_text"]], on="k", how="inner")
    y = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
    p = df["prob_spoof"].astype(float).to_numpy()
    return y, p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores",   required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--inferpack",required=True, help="for EER thr if requested")
    ap.add_argument("--thr",      default="eer", help="'eer' or a number like 0.5")
    ap.add_argument("--out",      required=True)
    args = ap.parse_args()

    y, p = load_pairs(args.scores, args.manifest)

    if args.thr.lower() == "eer":
        fpr, tpr, thr = roc_curve(y, p)
        idx = int(np.argmin(np.abs(tpr - (1 - fpr))))
        thr_use = float(thr[idx])
    else:
        thr_use = float(args.thr)

    yhat = (p >= thr_use).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()

    # Plot
    fig, ax = plt.subplots(figsize=(4.2,3.8))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["bonafide","spoof"]); ax.set_yticklabels(["bonafide","spoof"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (thr={thr_use:.3f})")

    for (i,j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color="black" if v < cm.max()/2 else "white", fontsize=12, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=220)

    print(json.dumps({
        "saved": args.out,
        "thr": thr_use,
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }, indent=2))

if __name__ == "__main__":
    main()
