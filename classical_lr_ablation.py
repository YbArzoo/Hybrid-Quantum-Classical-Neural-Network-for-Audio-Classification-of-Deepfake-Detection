# classical_lr_ablation.py
import os, glob
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.absolute((fnr - fpr)))
    return fpr[idx]

def load_chunks(feature_dir):
    z_files = sorted(glob.glob(os.path.join(feature_dir, "Z_*.npy")))
    y_files = sorted(glob.glob(os.path.join(feature_dir, "y_*.npy")))
    if not z_files: return None, None
    Z_all = np.vstack([np.load(f) for f in z_files])
    y_all = np.concatenate([np.load(f) for f in y_files])
    return Z_all, y_all

def main():
    feat_dir = "eval_embeddings"
    print(f"Loading classical 128-D features from {feat_dir}...")
    Z_eval, y_eval = load_chunks(feat_dir)
    
    if Z_eval is None:
        print(f"Error: Could not find chunks in {feat_dir}")
        return

    train_feat_path = r"features\w2v2aasist_xlsr_qpre_v5\Z_train_vqc.npy"
    train_label_path = r"features\w2v2aasist_xlsr_qpre_v5\y_train.npy"
    
    if os.path.exists(train_feat_path):
        print("Loading training data...")
        Z_train = np.load(train_feat_path)
        y_train = np.load(train_label_path)
    else:
        print("Training data not found. Falling back to an 80/20 split of eval_embeddings for ablation.")
        from sklearn.model_selection import train_test_split
        Z_train, Z_eval, y_train, y_eval = train_test_split(Z_eval, y_eval, test_size=0.2, random_state=42)

    print("Scaling features...")
    scaler = StandardScaler().fit(Z_train)
    Z_train_scaled = scaler.transform(Z_train)
    Z_eval_scaled = scaler.transform(Z_eval)

    print("Training Classical L1 Logistic Regression...")
    clf = LogisticRegression(penalty='l1', solver='liblinear', C=0.105, class_weight='balanced', max_iter=6000)
    clf.fit(Z_train_scaled, y_train)

    print("Evaluating Classical Ablation...")
    y_pred_probs = clf.predict_proba(Z_eval_scaled)[:, 1]
    y_pred_labels = clf.predict(Z_eval_scaled)

    auc = roc_auc_score(y_eval, y_pred_probs)
    acc = accuracy_score(y_eval, y_pred_labels)
    eer = compute_eer(y_eval, y_pred_probs)

    print("\n" + "="*45)
    print(" CLASSICAL LR ABLATION METRICS (128-D)")
    print("="*45)
    print(f" AUC: {auc:.4f}")
    print(f" EER: {eer:.4f}")
    print(f" ACC: {acc:.4f}")
    print(f" Active Parameters: {np.sum(np.abs(clf.coef_) > 1e-8)}")
    print("="*45 + "\n")

if __name__ == "__main__":
    main()