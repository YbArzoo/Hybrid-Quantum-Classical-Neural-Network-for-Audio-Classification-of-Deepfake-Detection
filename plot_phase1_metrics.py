# plot_phase1_metrics.py
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay, DetCurveDisplay
from q_eval_pqc_v3 import QuantumHeadV3

def load_chunks(feature_dir):
    """Loads all saved .npy chunks."""
    z_files = sorted(glob.glob(os.path.join(feature_dir, "Z_*.npy")))
    y_files = sorted(glob.glob(os.path.join(feature_dir, "y_*.npy")))
    Z_all = np.vstack([np.load(f) for f in z_files])
    y_all = np.concatenate([np.load(f) for f in y_files])
    return Z_all, y_all

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.absolute((fnr - fpr)))
    return fpr[idx], thresholds[idx]

def main():
    out_dir = "artifacts"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading classical Eval features and Quantum Inferpack...")
    Z_eval, y_eval = load_chunks("eval_embeddings")
    inferpack = joblib.load(os.path.join(out_dir, "vqc_compact_inferpack_new.joblib"))
    
    config = inferpack["pqc_config"]
    classifier = inferpack["classifier"]

    print("Re-initializing Quantum Head...")
    shots = None if config["shots"] <= 0 else int(config["shots"])
    pqc = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=config["layers"], 
        tiles=config["tiles"], angle_scale=1.0, shots=shots
    )

    print("Generating Quantum Predictions...")
    Q_eval = pqc.transform(Z_eval)
    y_pred_probs = classifier.predict_proba(Q_eval)[:, 1]

    # Calculate EER Threshold
    eer, eer_thresh = compute_eer(y_eval, y_pred_probs)
    y_pred_labels = (y_pred_probs >= eer_thresh).astype(int)

    # ---------------------------------------------------------
    # PLOT 1: ROC Curve
    # ---------------------------------------------------------
    print("Generating ROC Curve...")
    fpr, tpr, _ = roc_curve(y_eval, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#1f77b4', lw=2, label=f'Quantum Head (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ASVspoof 2019 LA)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "journal_roc_curve.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # PLOT 2: DET Curve
    # ---------------------------------------------------------
    print("Generating DET Curve...")
    fig, ax = plt.subplots(figsize=(8, 6))
    DetCurveDisplay.from_predictions(y_eval, y_pred_probs, ax=ax, name=f"Quantum Head (EER={eer*100:.2f}%)", color='#d62728', lw=2)
    plt.title('Detection Error Tradeoff (DET) Curve', fontsize=14, fontweight='bold')
    plt.xlabel('False Alarm Rate', fontsize=12, fontweight='bold')
    plt.ylabel('Miss Rate', fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3, which='both', linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "journal_det_curve.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # PLOT 3: Confusion Matrix
    # ---------------------------------------------------------
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_eval, y_pred_labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Bonafide (0)', 'Spoof (1)'])
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
    plt.title(f'Confusion Matrix at EER Threshold ({eer_thresh:.4f})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "journal_confusion_matrix.png"), dpi=300)
    plt.close()

    print(f"All graphs successfully saved to the '{out_dir}' folder at 300 DPI!")

if __name__ == "__main__":
    main()