# plot_params_vs_auc_v5.py
import os, json, argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

MAP = {"bonafide":0,"bona-fide":0,"genuine":0,"real":0,"spoof":1,"spoofed":1,"fake":1}

def normpath(p):
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

def auc_bootstrap_ci(y, p, n_boot=1000, alpha=0.05, seed=123):
    """Nonparametric bootstrap CI for AUC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # skip resamples that are single-class
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if not aucs:
        return float("nan"), float("nan")
    lo = float(np.quantile(aucs, alpha/2))
    hi = float(np.quantile(aucs, 1 - alpha/2))
    return lo, hi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_vqc_csv", required=True, help="per-file VQC scores CSV (file, prob_spoof)")
    ap.add_argument("--manifest",       required=True, help="manifest CSV (path, label_text, ...)")
    ap.add_argument("--featdir",        required=True, help="features dir with classical_baselines.joblib and Z_dev_vqc.npy")
    ap.add_argument("--inferpack",      required=True, help="vqc_compact_inferpack.joblib")
    ap.add_argument("--out",            required=True, help="output PNG path")
    ap.add_argument("--boots", type=int, default=1000, help="bootstrap iters for CI")
    ap.add_argument("--alpha", type=float, default=0.05, help="1-CI level (default 95%%)")
    args = ap.parse_args()

    # --- VQC AUC from per-file CSV ---
    df_s = pd.read_csv(args.scores_vqc_csv)
    if "file" not in df_s.columns or "prob_spoof" not in df_s.columns:
        raise SystemExit(f"{args.scores_vqc_csv} must have columns: file, prob_spoof")
    df_s["k"] = df_s["file"].map(normpath)

    df_m = pd.read_csv(args.manifest)
    if "path" not in df_m.columns or "label_text" not in df_m.columns:
        raise SystemExit(f"{args.manifest} must have columns: path, label_text")
    df_m["k"] = df_m["path"].map(normpath)

    df = pd.merge(df_s[["k","prob_spoof"]], df_m[["k","label_text"]], on="k", how="inner")
    if len(df) == 0:
        raise SystemExit("Join produced 0 rows; path/file mismatch?")
    y_vqc = df["label_text"].astype(str).str.lower().map(MAP).astype(int).to_numpy()
    p_vqc = df["prob_spoof"].astype(float).to_numpy()
    auc_vqc = float(roc_auc_score(y_vqc, p_vqc))
    lo_vqc, hi_vqc = auc_bootstrap_ci(y_vqc, p_vqc, n_boot=args.boots, alpha=args.alpha)

    # --- Baselines AUC from arrays ---
    Zdv = np.load(os.path.join(args.featdir, "Z_dev_vqc.npy"))
    ydv = np.load(os.path.join(args.featdir, "y_dev.npy"))
    pack = joblib.load(os.path.join(args.featdir, "classical_baselines.joblib"))
    sc, log, svm_cal = pack["scaler"], pack["logreg"], pack["svm_cal"]
    Zdv1 = sc.transform(Zdv)

    p_log = log.predict_proba(Zdv1)[:,1]
    p_svm = svm_cal.predict_proba(Zdv1)[:,1]
    auc_log = float(roc_auc_score(ydv, p_log))
    auc_svm = float(roc_auc_score(ydv, p_svm))
    lo_log, hi_log = auc_bootstrap_ci(ydv, p_log, n_boot=args.boots, alpha=args.alpha)
    lo_svm, hi_svm = auc_bootstrap_ci(ydv, p_svm, n_boot=args.boots, alpha=args.alpha)

    # --- Parameter counts (head only) ---
    n_feat_baseline = Zdv.shape[1]
    params_log = n_feat_baseline + 1                 # LogReg (weights + bias)
    params_svm = n_feat_baseline + 1 + 2            # LinearSVM + Platt (w+b + A,B)
    ip = joblib.load(args.inferpack)
    params_vqc = int(len(ip["keep_idx"])) + 1        # pruned LogReg (k weights + bias)

    # --- Plot with CIs ---
    labels = [
        f"LogReg\n({params_log} params)",
        f"SVM+Platt\n({params_svm} params)",
        f"VQC-compact\n({params_vqc} params)",
    ]
    aucs = [auc_log, auc_svm, auc_vqc]
    # error bars (lower/upper deltas)
    errs_lower = [auc_log - lo_log, auc_svm - lo_svm, auc_vqc - lo_vqc]
    errs_upper = [hi_log - auc_log, hi_svm - auc_svm, hi_vqc - auc_vqc]

    plt.figure(figsize=(7.2,4.2))
    bars = plt.bar(labels, aucs, yerr=[errs_lower, errs_upper], capsize=6)
    for b, v in zip(bars, aucs):
        plt.text(b.get_x()+b.get_width()/2, v+0.006, f"{v:.3f}", ha="center", va="bottom")
    plt.ylim(0.0, 1.02)
    plt.ylabel("AUC")
    plt.title("AUC vs. Classifier Parameter Count (SpoofCeleb dev)\n(head-only params; CNN frozen/shared)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=200)

    print(json.dumps({
        "saved": args.out,
        "auc": {"logreg":auc_log,"svm_platt":auc_svm,"vqc_compact":auc_vqc},
        "auc_ci95": {
            "logreg": [lo_log, hi_log],
            "svm_platt": [lo_svm, hi_svm],
            "vqc_compact": [lo_vqc, hi_vqc],
        },
        "params":{"logreg":params_log,"svm_platt":params_svm,"vqc_compact":params_vqc}
    }, indent=2))

if __name__ == "__main__":
    main()
