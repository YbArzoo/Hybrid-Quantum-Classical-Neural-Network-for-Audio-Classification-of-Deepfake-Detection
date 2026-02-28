# evaluate_quantum_pipeline.py
import os
import glob
import argparse
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from q_eval_pqc_v3 import QuantumHeadV3

def compute_eer(y_true, y_scores):
    """Calculates the Equal Error Rate (EER)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_threshold_idx = np.nanargmin(np.absolute((fnr - fpr)))
    eer = fpr[eer_threshold_idx]
    return eer, thresholds[eer_threshold_idx]

def load_chunks(feature_dir):
    """Loads and concatenates all saved .npy chunks in a directory."""
    z_files = sorted(glob.glob(os.path.join(feature_dir, "Z_*.npy")))
    y_files = sorted(glob.glob(os.path.join(feature_dir, "y_*.npy")))
    
    if not z_files:
        raise FileNotFoundError(f"No feature chunks found in {feature_dir}")
        
    Z_all = np.vstack([np.load(f) for f in z_files])
    y_all = np.concatenate([np.load(f) for f in y_files])
    return Z_all, y_all

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-feat-dir", required=True, help="Directory with train 128-D classical chunks")
    parser.add_argument("--eval-feat-dir", required=True, help="Directory with eval 128-D classical chunks")
    parser.add_argument("--out-dir", default="artifacts", help="Where to save the inferpack and metrics")
    parser.add_argument("--tiles", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--shots", type=int, default=0) # 0 for analytic simulation
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading classical 128-D feature chunks...")
    Z_train, y_train = load_chunks(args.train_feat_dir)
    Z_eval, y_eval = load_chunks(args.eval_feat_dir)
    print(f"Loaded Train: {Z_train.shape}, Eval: {Z_eval.shape}")

    print("Initializing 8-qubit Quantum Head (PQC v3)...")
    # shots=None or 0 implies analytic statevector simulation in PennyLane/Qiskit
    shots = None if args.shots <= 0 else int(args.shots)
    pqc = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=args.layers, 
        tiles=args.tiles, angle_scale=1.0, shots=shots
    )

    print("Transforming classical features through the Quantum Circuit...")
    # This maps the 128-D classical space into the quantum Hilbert space
    # and measures the expectation values to produce the quantum features
    Q_train = pqc.transform(Z_train)
    Q_eval = pqc.transform(Z_eval)
    print(f"Quantum features shape: {Q_train.shape}")

    print("Training the final L1-pruned classifier on Quantum features...")
    # L1 penalty ensures sparsity (pruning down to ~19 parameters as per your MODEL_CARD)
    classifier = LogisticRegression(penalty='l1', solver='liblinear', class_weight='balanced', C=0.5, max_iter=1000)
    classifier.fit(Q_train, y_train)

    # Evaluate
    print("Evaluating Quantum Pipeline on ASVspoof Eval Set...")
    y_pred_probs = classifier.predict_proba(Q_eval)[:, 1]
    y_pred_labels = classifier.predict(Q_eval)

    # Calculate Metrics
    auc = roc_auc_score(y_eval, y_pred_probs)
    acc = accuracy_score(y_eval, y_pred_labels)
    eer, eer_thresh = compute_eer(y_eval, y_pred_probs)

    print("\n" + "="*40)
    print(" TASLP JOURNAL METRICS (QUANTUM HEAD)")
    print("="*40)
    print(f" AUC: {auc:.4f}")
    print(f" EER: {eer:.4f} (Threshold: {eer_thresh:.4f})")
    print(f" ACC: {acc:.4f}")
    print(f" Kept Parameters: {np.sum(classifier.coef_ != 0)} (Target: ~19)")
    print("="*40 + "\n")

    # Save the Inferpack
    inferpack_path = os.path.join(args.out_dir, "vqc_compact_inferpack_new.joblib")
    joblib.dump({"pqc_config": args.__dict__, "classifier": classifier}, inferpack_path)
    print(f"Saved Quantum Inferpack to {inferpack_path}")

if __name__ == "__main__":
    main()