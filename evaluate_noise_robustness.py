# evaluate_noise_robustness.py
import os, glob, joblib, argparse
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from q_eval_pqc_v3 import QuantumHeadV3

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.absolute((fnr - fpr)))
    return fpr[idx], thresholds[idx]

def load_chunks(feature_dir):
    z_files = sorted(glob.glob(os.path.join(feature_dir, "Z_*.npy")))
    y_files = sorted(glob.glob(os.path.join(feature_dir, "y_*.npy")))
    if not z_files:
        raise FileNotFoundError(f"No .npy files found in {feature_dir}")
    Z_all = np.vstack([np.load(f) for f in z_files])
    y_all = np.concatenate([np.load(f) for f in y_files])
    return Z_all, y_all

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat-dir", required=True, help="Directory containing the extracted .npy chunks")
    args = parser.parse_args()

    print(f"Loading features from {args.feat_dir}...")
    Z_eval, y_eval = load_chunks(args.feat_dir)
    
    print("Loading trained Quantum Inferpack...")
    # Kept your exact filename here:
    inferpack = joblib.load("artifacts/vqc_compact_inferpack_new.joblib")
    config = inferpack["pqc_config"]
    classifier = inferpack["classifier"]

    print("Re-initializing 8-qubit Quantum Head...")
    shots = None if config["shots"] <= 0 else int(config["shots"])
    pqc = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=config["layers"], 
        tiles=config["tiles"], angle_scale=1.0, shots=shots
    )

    print("Transforming features through the Quantum Circuit...")
    Q_eval = pqc.transform(Z_eval)
    
    print("Evaluating robustness...")
    y_pred_probs = classifier.predict_proba(Q_eval)[:, 1]
    y_pred_labels = classifier.predict(Q_eval)

    auc = roc_auc_score(y_eval, y_pred_probs)
    acc = accuracy_score(y_eval, y_pred_labels)
    eer, eer_thresh = compute_eer(y_eval, y_pred_probs)

    print("\n" + "="*50)
    print(f" EVALUATION METRICS FOR: {args.feat_dir}")
    print("="*50)
    print(f" AUC: {auc:.4f}")
    print(f" EER: {eer:.4f} (Threshold: {eer_thresh:.4f})")
    print(f" ACC: {acc:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()