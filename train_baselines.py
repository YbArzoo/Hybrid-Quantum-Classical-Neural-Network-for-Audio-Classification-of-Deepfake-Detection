# train_baselines.py  (LogReg + LinearSVM with Platt scaling)
import os, joblib, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

OUT = r"E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v5"

Ztr = np.load(os.path.join(OUT,'Z_train_vqc.npy')); ytr = np.load(os.path.join(OUT,'y_train.npy'))
Zdv = np.load(os.path.join(OUT,'Z_dev_vqc.npy'));   ydv = np.load(os.path.join(OUT,'y_dev.npy'))

sc = StandardScaler().fit(Ztr)
Ztr1 = sc.transform(Ztr)

# Logistic Regression baseline
log = LogisticRegression(max_iter=8000, class_weight="balanced").fit(Ztr1, ytr)

# Linear SVM + Platt scaling
svm = LinearSVC(class_weight="balanced")
svm_cal = CalibratedClassifierCV(svm, method="sigmoid", cv=3).fit(Ztr1, ytr)

joblib.dump({"scaler": sc, "logreg": log, "svm_cal": svm_cal},
            os.path.join(OUT, "classical_baselines.joblib"))
print("Saved:", os.path.join(OUT, "classical_baselines.joblib"))
