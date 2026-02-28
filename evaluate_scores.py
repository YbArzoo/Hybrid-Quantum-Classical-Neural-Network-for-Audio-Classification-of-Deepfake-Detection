# eval_scores.py  (hardened)
import os, json, argparse
import numpy as np
import pandas as pd
from joblib import load as joblib_load
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve


def normpath(p):
    """Normalize file paths for safe joining/merging across CSVs."""
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))


def coerce_labels(series: pd.Series, label_col_name: str) -> np.ndarray:
    """
    Map ground-truth labels to {0,1} with an explicit, fail-fast policy.
    We assume your dataset uses: bonafide→0, spoof→1.
    """
    s = series

    # Numeric types: allow {0,1} or {-1,1}
    if np.issubdtype(s.dtype, np.number):
        arr = s.astype(int).to_numpy()
        uniq = set(np.unique(arr))
        if uniq == {0, 1}:
            return arr
        if uniq == {-1, 1}:
            return ((arr + 1) // 2).astype(int)
        raise ValueError(
            f"Numeric labels in '{label_col_name}' not in {{0,1}} or {{-1,1}}: {sorted(uniq)}"
        )

    # String types: explicit dictionary; raise if unknown token is seen
    s = s.astype(str).str.strip().str.lower()
    MAP = {
        "bonafide": 0, "bona fide": 0, "bona-fide": 0, "genuine": 0, "real": 0,
        "spoof": 1, "spoofed": 1, "fake": 1
    }
    unknown = sorted(set(s.unique()) - set(MAP.keys()))
    if unknown:
        raise ValueError(
            f"Unknown label tokens in '{label_col_name}': {unknown}. "
            f"Expected one of {sorted(MAP.keys())}."
        )
    return s.map(MAP).astype(int).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="scores CSV from score_manifest_pqc.py (file, prob_spoof, ...)")
    ap.add_argument("--manifest", required=True, help="original manifest CSV with ground-truth labels")
    ap.add_argument("--inferpack", required=True, help=".../vqc_compact_inferpack.joblib (to read thr_eer)")
    ap.add_argument("--label-col", default=None,
                    help="Manifest column for GT (e.g., label_text or label_id). If omitted, tries common names.")
    ap.add_argument("--out", required=True, help="metrics JSON output path")
    ap.add_argument("--flip-prob", action="store_true",
                    help="Interpret prob_spoof as 1 - prob_spoof (useful for debugging old CSVs).")
    ap.add_argument("--debug", action="store_true", help="Print extra diagnostics.")
    args = ap.parse_args()

    # Load scores
    df_s = pd.read_csv(args.scores)
    needed = {"file", "prob_spoof"}
    if not needed.issubset(df_s.columns):
        raise KeyError(f"{args.scores} must contain columns: {sorted(needed)} (got {list(df_s.columns)})")
    df_s["file_norm"] = df_s["file"].map(normpath)

    # Load manifest & choose label column
    df_m = pd.read_csv(args.manifest)
    cand_cols = ["label", "target", "y", "is_spoof", "spoof_label", "class", "gt",
                 "label_id", "label_text"]
    if args.label_col:
        lbl_col = args.label_col
        if lbl_col not in df_m.columns:
            raise KeyError(f"--label-col '{lbl_col}' not found in manifest. Columns: {list(df_m.columns)}")
    else:
        lbl_col = next((c for c in cand_cols if c in df_m.columns), None)
        if lbl_col is None:
            raise KeyError(f"No label column found. Manifest columns: {list(df_m.columns)}. "
                           f"Expected one of {cand_cols} or pass --label-col.")

    # Identify manifest path column
    path_col = "path" if "path" in df_m.columns else next((c for c in df_m.columns if "path" in c.lower()), None)
    if path_col is None:
        raise KeyError("Could not find a path column in manifest (expected 'path').")
    df_m["file_norm"] = df_m[path_col].map(normpath)

    # Merge
    df = pd.merge(df_s[["file_norm", "prob_spoof"]],
                  df_m[["file_norm", lbl_col]],
                  on="file_norm", how="inner")

    if args.debug:
        print(f"[DEBUG] scores rows: {len(df_s)}, manifest rows: {len(df_m)}, merged rows: {len(df)}")

    if len(df) == 0:
        raise RuntimeError(
            "Join produced 0 rows. Check that 'file' in scores and 'path' in manifest refer to the same files."
        )

    # Guard against NaNs and duplicates
    if df["prob_spoof"].isna().any():
        raise ValueError("NaNs found in prob_spoof after merge.")
    # (Optional) if duplicates exist, you can aggregate or drop; here we fail fast:
    dups = df.duplicated(subset=["file_norm"]).sum()
    if dups > 0 and args.debug:
        print(f"[DEBUG] Warning: {dups} duplicated file_norm rows after merge.")

    # Ground truth
    y = coerce_labels(df[lbl_col], lbl_col)

    # Predictions (probabilities)
    p = df["prob_spoof"].astype(float).to_numpy()
    if args.flip_prob:
        p = 1.0 - p

    # Debug summaries
    if args.debug:
        y_counts = dict(zip(*np.unique(y, return_counts=True)))
        print(f"[DEBUG] class balance (y): {y_counts}")
        print(f"[DEBUG] prob summary: min={p.min():.4f} max={p.max():.4f} "
              f"mean={p.mean():.4f} std={p.std(ddof=1):.4f}")

    # Load EER threshold (consistent with training)
    pack = joblib_load(args.inferpack)
    thr_eer = float(pack.get("thr_eer", 0.5))

    # Metrics
    auc = float(roc_auc_score(y, p))
    acc05 = float(accuracy_score(y, (p >= 0.5)))     # use >= for consistency
    f105 = float(f1_score(y, (p >= 0.5)))

    fpr, tpr, thr = roc_curve(y, p)
    idx = int(np.argmin(np.abs(tpr - (1 - fpr))))
    eer = float(0.5 * (fpr[idx] + (1 - tpr[idx])))

    acc_eerthr = float(accuracy_score(y, (p >= thr_eer)))  # use >= to match predict_one
    f1_eerthr  = float(f1_score(y, (p >= thr_eer)))

    metrics = {
        "n": int(len(df)),
        "label_col": lbl_col,
        "AUC": auc,
        "ACC@0.5": acc05,
        "F1@0.5": f105,
        "EER": eer,
        "thr_EER_saved": thr_eer,
        "ACC@EERthr": acc_eerthr,
        "F1@EERthr": f1_eerthr,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
