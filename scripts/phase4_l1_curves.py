"""Phase 4: sparse (L1) logistic read-outs on fixed feature maps -> curves of trainable params vs EER.

Features: raw 160-D (StandardScaler fit on train), untrained quantum circuit (L=2, theta ~ U(-0.1, 0.1) like the
original, one draw per seed), random Fourier features (one draw per seed), and the paper's _LiteVQC map
(seed 688, fixed). Solver: liblinear L1, class_weight=balanced, tol=1e-6 (converged: the non-zero count no
longer depends on the solver seed, unlike the default tol used in the audit).
Params = non-zero weights + intercept if non-zero. Each C is scored on eval once; 'dev_selected' uses dev only.
Writes results/phase4_l1_curves.json.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hqcnn.circuits import qfeatures
from hqcnn.data import load
from hqcnn.features import lite_features, rff_features
from hqcnn.metrics import eer, summary
from hqcnn.results import run_info, save

C_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
SEEDS = [0, 1, 2, 3, 4]


def feature_maps(Xtr, Xdev, Xe):
    """name -> function(seed) -> (Ftr, Fdev, Fe)."""
    sc = StandardScaler().fit(Xtr)
    raw = tuple(sc.transform(X) for X in (Xtr, Xdev, Xe))
    lite = tuple(lite_features(X) for X in (Xtr, Xdev, Xe))

    def quantum(seed):
        th = np.random.default_rng(seed).uniform(-0.1, 0.1, size=(2, 8))
        return tuple(qfeatures(X, th) for X in (Xtr, Xdev, Xe))

    return {"raw_scaled": lambda s: raw, "quantum_untrained": quantum,
            "rff": lambda s: tuple(rff_features(X, s) for X in (Xtr, Xdev, Xe)), "lite_vqc": lambda s: lite}


def main():
    print(run_info())
    warnings.filterwarnings("error", category=ConvergenceWarning)  # an unconverged fit must not pass silently
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    Xe, ye, _ = load("eval")
    out = {}
    for fname, fmap in feature_maps(Xtr, Xdev, Xe).items():
        per_c = {C: [] for C in C_GRID}
        for seed in SEEDS:
            Ftr, Fdev, Fe = fmap(seed)
            for C in C_GRID:
                m = LogisticRegression(l1_ratio=1, solver="liblinear", class_weight="balanced", C=C, tol=1e-6,
                                       max_iter=100_000, random_state=seed).fit(Ftr, ytr)
                nz = int((m.coef_ != 0).sum())
                de, thr = eer(ydev, m.decision_function(Fdev), return_threshold=True)
                se = m.decision_function(Fe)
                per_c[C].append({"seed": seed, "nonzero_weights": nz,
                                 "trainable_params": nz + int(m.intercept_[0] != 0), "dev_eer": de,
                                 "dev_eer_threshold": thr, **summary(ye, se, (se >= thr).astype(int))})
        rows = []
        for C, runs in per_c.items():
            p = [r["trainable_params"] for r in runs]
            rows.append({"C": C, "params_mean": float(np.mean(p)), "params_min": min(p), "params_max": max(p),
                         "dev_eer_mean": float(np.mean([r["dev_eer"] for r in runs])),
                         **{f"eval_{k}_{a}": float(f([r[k] for r in runs])) for k in ("eer", "auc", "acc")
                            for a, f in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1)))},
                         "per_seed": runs})
            r = rows[-1]
            print(f"{fname:18s} C={C:<6} params {r['params_min']}-{r['params_max']}  dev EER {100 * r['dev_eer_mean']:.3f}%  "
                  f"eval EER {100 * r['eval_eer_mean']:.3f} ± {100 * r['eval_eer_std']:.3f}%  AUC {r['eval_auc_mean']:.4f}",
                  flush=True)
        sel = min(rows, key=lambda r: r["dev_eer_mean"])
        out[fname] = {"curve": rows, "dev_selected_C": sel["C"]}
    config = {"C_grid": C_GRID, "seeds": SEEDS, "solver": "liblinear L1 (l1_ratio=1), class_weight=balanced, tol=1e-6",
              "maps": {"raw_scaled": "StandardScaler fit on train", "quantum_untrained": "L=2, theta=U(-0.1,0.1) seeded per run",
                       "rff": "cos(W a + b), W~N(0,1) 8x8 shared, b~U(0,2pi), seeded per run",
                       "lite_vqc": "original _LiteVQC, seed 688 (verified: reproduces the paper's AUC 0.9979)"},
              "accuracy_threshold": "dev EER threshold"}
    print(save("phase4_l1_curves", config, out))


if __name__ == "__main__":
    main()
