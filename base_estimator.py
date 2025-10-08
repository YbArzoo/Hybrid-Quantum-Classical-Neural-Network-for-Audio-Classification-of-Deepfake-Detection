# calibrate_svm.py
import argparse, os, numpy as np
from joblib import load, dump
from sklearn.calibration import CalibratedClassifierCV

ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True)
args = ap.parse_args()

Xtr = np.load(os.path.join(args.features, "train_X.npy"))
ytr = np.load(os.path.join(args.features, "train_y.npy"))
Xdv = np.load(os.path.join(args.features, "dev_X.npy"))
ydv = np.load(os.path.join(args.features, "dev_y.npy"))

clf = load(os.path.join(args.features, "clf.joblib"))  # your Pipeline(StandardScaler+SVC)

# In newer sklearn: use 'estimator=' (not base_estimator), and cv="prefit"
cal = CalibratedClassifierCV(estimator=clf, cv="prefit", method="isotonic")
cal.fit(Xdv, ydv)  # calibrate the probabilities on dev

dump(cal, os.path.join(args.features, "clf.joblib"))   # overwrite with calibrated model
print("Re-saved calibrated classifier.")
