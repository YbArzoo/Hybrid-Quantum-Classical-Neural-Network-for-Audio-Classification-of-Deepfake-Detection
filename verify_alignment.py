# verify_corr.py
import os, numpy as np, pandas as pd, joblib

OUT = r"E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v4"
MAN = r"E:\T2430422\Main Code\manifests\spoofceleb_dev_balanced.csv"
SCO = r"E:\T2430422\Main Code\artifacts\dev_scores_vqc.csv"

def norm(p):
    import os
    return os.path.normcase(os.path.normpath(str(p).strip().strip('"').strip("'")))

# array path
Z = np.load(os.path.join(OUT,'Z_dev_vqc.npy'))
y = np.load(os.path.join(OUT,'y_dev.npy'))
pack = joblib.load(os.path.join(OUT,"vqc_compact_inferpack.joblib"))
sc1, keep, sc2, clf = pack["scaler_l1"], np.array(pack["keep_idx"]), pack["scaler_2"], pack["clf"]
spoof_idx = int(pack.get("spoof_index", 1))

Z1 = sc1.transform(Z); Z2 = sc2.transform(Z1[:, keep])
p_array = clf.predict_proba(Z2)[:, spoof_idx]   # array-mode truth

# per-file path
dfm = pd.read_csv(MAN)
dfs = pd.read_csv(SCO)
dfm["k"] = dfm["path"].map(norm)
dfs["k"] = dfs["file"].map(norm)
m = pd.merge(dfm[["k"]], dfs[["k","prob_spoof"]], on="k", how="inner")

p_file = m["prob_spoof"].astype(float).to_numpy()
print("merged rows:", len(m))
print("array AUC baseline (on y_dev):", __import__("sklearn.metrics").metrics.roc_auc_score(y, p_array))
print("per-file prob summary:", p_file.min(), p_file.max(), p_file.mean(), p_file.std(ddof=1))

# If the manifests are in the same order used for Z_dev, compare directly:
if len(p_file) == len(p_array):
    import numpy as np
    r = np.corrcoef(p_array, p_file)[0,1]
    print("Pearson r (array vs per-file):", r)
