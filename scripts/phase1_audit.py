"""Phase 1: reproduce the audit's real-circuit and classical numbers (docs/reference/analysis_output.txt).

Blocks [B] and [C] of docs/reference/analysis.py. [A] (_LiteVQC) waits for Phase 4; [D] is not rerun
because it fits on eval. Every C in the sweep is scored on eval only to reproduce the audit, never to
choose a model. Writes results/phase1_audit.json.

The features are deterministic (circuit matches the audit's qsim to 1e-6), but liblinear's L1 solver
visits coordinates in random order and the audit ran with random_state=None. So we fit with solver
seeds 0-4 and call an audit value reproduced if it lies in our [min, max] over seeds, widened by the
metric's resolution (one bonafide utterance for EER, one utterance for ACC, 1e-3 for AUC).
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hqcnn.circuits import THETA_AUDIT, qfeatures
from hqcnn.data import NOISY, load
from hqcnn.metrics import summary
from hqcnn.results import run_info, save

SEEDS = [0, 1, 2, 3, 4]
# audit values: (AUC, EER %, ACC %) from docs/reference/analysis_output.txt
AUDIT_B = {"eval": (0.9916, 2.64, 94.27), "eval_10dB": (0.8467, 22.18, 65.18),
           "eval_10dB_QDC": (0.8264, 22.03, 83.35), "eval_wiener": (0.8419, 21.61, 92.90),
           "eval_reverb": (0.6705, 36.02, 90.35), "eval_10dB_first2000": (0.8560, 21.19, 65.80)}
AUDIT_B_NZ = 18
C_GRID = [0.002, 0.003, 0.005, 0.008, 0.01, 0.02, 0.05, 0.1, 0.5]
AUDIT_C = {  # (nz, AUC, EER %, ACC %) per C
    "classical_raw": [(9, .9945, 3.58, 92.28), (11, .9950, 3.37, 92.90), (12, .9956, 3.09, 93.39),
                      (17, .9963, 2.83, 93.81), (15, .9966, 2.71, 94.13), (15, .9969, 2.54, 94.45),
                      (26, .9971, 2.49, 94.78), (31, .9972, 2.41, 95.10), (35, .9974, 2.31, 95.44)],
    "quantum_untrained": [(4, .9779, 4.08, 90.54), (4, .9775, 4.13, 90.58), (5, .9777, 4.23, 90.77),
                          (5, .9781, 4.32, 91.10), (5, .9782, 4.36, 91.26), (5, .9783, 4.38, 91.63),
                          (8, .9801, 3.92, 91.89), (10, .9842, 3.18, 92.73), (18, .9914, 2.65, 94.28)],
}
KEYS = ["auc", "eer_pct", "acc_pct", "nonzero_weights", "trainable_params"]


def l1(C, max_iter, seed):
    return LogisticRegression(l1_ratio=1, solver="liblinear", class_weight="balanced", C=C,
                              max_iter=max_iter, random_state=seed)


def score(clf, X, y):
    m = summary(y, clf.decision_function(X), clf.predict(X))
    nz = int((clf.coef_ != 0).sum())
    return {"auc": m["auc"], "eer_pct": 100 * m["eer"], "acc_pct": 100 * m["acc"], "n": m["n"],
            "n_bonafide": int((y == 0).sum()), "nonzero_weights": nz,
            "trainable_params": nz + int(clf.intercept_[0] != 0)}


def agg(runs):
    """Per-seed dicts -> {key: {mean, std, min, max}} plus the raw runs."""
    out = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "min": float(min(v)),
               "max": float(max(v))} for k in KEYS for v in [[r[k] for r in runs]]}
    return {**out, "n": runs[0]["n"], "n_bonafide": runs[0]["n_bonafide"], "per_seed": runs}


def compare(a, auc, eer_pct, acc_pct, nz=None):
    tol = {"auc": 1e-3, "eer_pct": max(0.1, 100 / a["n_bonafide"]), "acc_pct": max(0.1, 100 / a["n"])}
    ref = {"auc": auc, "eer_pct": eer_pct, "acc_pct": acc_pct}
    ok = {k: a[k]["min"] - tol[k] <= ref[k] <= a[k]["max"] + tol[k] for k in ref}
    if nz is not None:
        ref["nonzero_weights"] = nz
        ok["nonzero_weights"] = a["nonzero_weights"]["min"] <= nz <= a["nonzero_weights"]["max"]
    return {"audit": ref, "tolerance": tol, "ok": ok}


def main():
    print(run_info())
    t0 = time.time()
    Xt, yt, _ = load("train")
    sets = {name: load(name)[:2] for name in ["eval"] + NOISY}
    Qt = qfeatures(Xt, THETA_AUDIT)
    Q = {name: qfeatures(X, THETA_AUDIT) for name, (X, _) in sets.items()}
    Q["eval_10dB_first2000"] = Q["eval_10dB"][:2000]
    sets["eval_10dB_first2000"] = (None, sets["eval_10dB"][1][:2000])

    # [B] untrained real circuit + L1 read-out exactly as the original repo (C=0.5, max_iter=1000)
    runs = {name: [] for name in Q}
    for seed in SEEDS:
        clf = l1(0.5, 1000, seed).fit(Qt, yt)
        for name in Q:
            runs[name].append(score(clf, Q[name], sets[name][1]))
    block_b = {name: agg(r) for name, r in runs.items()}
    for name, ref in AUDIT_B.items():
        block_b[name]["vs_audit"] = compare(block_b[name], *ref, nz=AUDIT_B_NZ if name == "eval" else None)

    # [C] fair sweep: train on train, score on full eval
    sc = StandardScaler().fit(Xt)
    feats = {"classical_raw": (sc.transform(Xt), sc.transform(sets["eval"][0])),
             "quantum_untrained": (Qt, Q["eval"])}
    ye = sets["eval"][1]
    block_c = {}
    for fname, (A, B) in feats.items():
        block_c[fname] = []
        for C, (nz, auc, eer_pct, acc_pct) in zip(C_GRID, AUDIT_C[fname]):
            a = agg([score(l1(C, 6000, s).fit(A, yt), B, ye) for s in SEEDS])
            block_c[fname].append({"C": C, **a, "vs_audit": compare(a, auc, eer_pct, acc_pct, nz=nz)})

    oks = [v for b in block_b.values() if "vs_audit" in b for v in b["vs_audit"]["ok"].values()]
    oks += [v for rows in block_c.values() for r in rows for v in r["vs_audit"]["ok"].values()]
    metrics = {"block_B_real_circuit_C0.5": block_b, "block_C_fair_sweep": block_c,
               "reproduced": f"{sum(oks)}/{len(oks)} audit values inside seed range +- resolution",
               "runtime_s": round(time.time() - t0, 1)}
    config = {
        "purpose": "audit reproduction; eval scores here are not used to choose anything",
        "theta": THETA_AUDIT.tolist(),
        "theta_source": "np.random.default_rng(688).uniform(-0.1,0.1,(2,8)), never trained",
        "circuit": "20 tiles x 8 qubits, per-tile standardisation, x*pi/4 clipped to +-(pi/2-1e-4), "
                   "RY(x+theta0), CNOT ring, RY(theta1), CNOT ring, <Z>, analytic (no shots)",
        "readout": "sklearn LogisticRegression L1 (l1_ratio=1) liblinear class_weight=balanced, default tol",
        "solver_seeds": SEEDS,
        "block_B": {"C": 0.5, "max_iter": 1000, "features": "quantum, unscaled"},
        "block_C": {"C_grid": C_GRID, "max_iter": 6000, "classical_scaler": "StandardScaler fit on train"},
        "accuracy_threshold": "decision_function = 0 (sklearn predict); not tuned",
        "reproduction_rule": "audit value in [min, max] over seeds, widened by resolution "
                             "(AUC 1e-3; EER max(0.1, 100/n_bonafide) pp; ACC max(0.1, 100/n) pp)",
    }
    print(save("phase1_audit", config, metrics))

    def line(a):
        return (f"AUC {a['auc']['mean']:.4f}±{a['auc']['std']:.4f}  EER {a['eer_pct']['mean']:5.2f}±"
                f"{a['eer_pct']['std']:.2f}%  ACC {a['acc_pct']['mean']:5.2f}%  "
                f"nz {a['nonzero_weights']['min']:.0f}-{a['nonzero_weights']['max']:.0f}")

    def flag(a):
        return "" if "vs_audit" not in a else (
            "ok" if all(a["vs_audit"]["ok"].values()) else f"MISS {[k for k, v in a['vs_audit']['ok'].items() if not v]}")

    print("\n[B] untrained circuit, C=0.5")
    for name, a in block_b.items():
        print(f"  {name:22s} {line(a)}  {flag(a)}")
    for fname, rows in block_c.items():
        print(f"[C] {fname}")
        for r in rows:
            print(f"  C={r['C']:<6} {line(r)} (audit nz {r['vs_audit']['audit']['nonzero_weights']:2d})  {flag(r)}")
    print(metrics["reproduced"], f"{metrics['runtime_s']}s")


if __name__ == "__main__":
    main()
