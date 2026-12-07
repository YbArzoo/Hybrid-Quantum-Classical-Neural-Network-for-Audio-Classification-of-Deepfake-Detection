"""Phase 1: reproduce the audit's real-circuit and classical numbers (docs/reference/analysis_output.txt).

Blocks [B] and [C] of docs/reference/analysis.py. [A] (_LiteVQC) waits for Phase 4; [D] is not rerun
because it fits on eval. Every C in the sweep is scored on eval only to reproduce the audit, never to
choose a model. Writes results/phase1_audit.json.
"""
import time

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hqcnn.circuits import THETA_AUDIT, qfeatures
from hqcnn.data import NOISY, load
from hqcnn.metrics import summary
from hqcnn.results import run_info, save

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
TOL = {"auc": 1e-3, "eer_pct": 0.1, "acc_pct": 0.1}  # audit printed 4 / 2 decimals


def l1(C, max_iter):
    return LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", C=C,
                              max_iter=max_iter, random_state=0)


def score(clf, X, y):
    m = summary(y, clf.decision_function(X), clf.predict(X))
    return {**m, "eer_pct": 100 * m["eer"], "acc_pct": 100 * m["acc"]}


def compare(ours, auc, eer_pct, acc_pct):
    ref = {"auc": auc, "eer_pct": eer_pct, "acc_pct": acc_pct}
    diff = {k: ours[k] - v for k, v in ref.items()}
    return {"audit": ref, "diff": diff, "within_tol": all(abs(diff[k]) <= TOL[k] for k in TOL)}


def n_params(clf):
    nz = int((clf.coef_ != 0).sum())
    return {"nonzero_weights": nz, "nonzero_intercept": bool(clf.intercept_[0] != 0),
            "trainable_params": nz + int(clf.intercept_[0] != 0)}


def main():
    print(run_info())
    t0 = time.time()
    Xt, yt, _ = load("train")
    sets = {name: load(name)[:2] for name in ["eval"] + NOISY}
    Qt = qfeatures(Xt, THETA_AUDIT)
    Q = {name: qfeatures(X, THETA_AUDIT) for name, (X, _) in sets.items()}

    # [B] untrained real circuit + L1 read-out exactly as the original repo (C=0.5, max_iter=1000)
    clf = l1(0.5, 1000).fit(Qt, yt)
    block_b = {"params": n_params(clf), "audit_nonzero_weights": AUDIT_B_NZ, "sets": {}}
    for name, (_, y) in sets.items():
        block_b["sets"][name] = score(clf, Q[name], y)
    y10 = sets["eval_10dB"][1]
    block_b["sets"]["eval_10dB_first2000"] = score(clf, Q["eval_10dB"][:2000], y10[:2000])
    for name, ref in AUDIT_B.items():
        block_b["sets"][name]["vs_audit"] = compare(block_b["sets"][name], *ref)

    # [C] fair sweep: train on train, score on full eval
    sc = StandardScaler().fit(Xt)
    feats = {"classical_raw": (sc.transform(Xt), sc.transform(sets["eval"][0])),
             "quantum_untrained": (Qt, Q["eval"])}
    block_c = {}
    for fname, (A, B) in feats.items():
        rows = []
        for C, (nz_a, auc, eer_pct, acc_pct) in zip(C_GRID, AUDIT_C[fname]):
            cf = l1(C, 6000).fit(A, yt)
            r = {"C": C, **n_params(cf), **score(cf, B, sets["eval"][1])}
            r["vs_audit"] = {**compare(r, auc, eer_pct, acc_pct), "audit_nonzero_weights": nz_a}
            rows.append(r)
        block_c[fname] = rows

    checks = [v["vs_audit"]["within_tol"] for v in block_b["sets"].values() if "vs_audit" in v]
    checks += [r["vs_audit"]["within_tol"] for rows in block_c.values() for r in rows]
    nz_match = [block_b["params"]["nonzero_weights"] == AUDIT_B_NZ] + [
        r["nonzero_weights"] == r["vs_audit"]["audit_nonzero_weights"] for rows in block_c.values() for r in rows]
    metrics = {"block_B_real_circuit_C0.5": block_b, "block_C_fair_sweep": block_c,
               "reproduced": {"metrics_within_tol": f"{sum(checks)}/{len(checks)}",
                              "nonzero_counts_match": f"{sum(nz_match)}/{len(nz_match)}"},
               "runtime_s": round(time.time() - t0, 1)}
    config = {
        "purpose": "audit reproduction; eval scores here are not used to choose anything",
        "theta": THETA_AUDIT.tolist(), "theta_source": "np.random.default_rng(688).uniform(-0.1,0.1,(2,8)), never trained",
        "circuit": "20 tiles x 8 qubits, per-tile standardisation, x*pi/4 clipped to +-(pi/2-1e-4), "
                   "RY(x+theta0), CNOT ring, RY(theta1), CNOT ring, <Z>, analytic (no shots)",
        "readout": "sklearn LogisticRegression L1 liblinear class_weight=balanced random_state=0",
        "block_B": {"C": 0.5, "max_iter": 1000, "features": "quantum, unscaled"},
        "block_C": {"C_grid": C_GRID, "max_iter": 6000, "classical_scaler": "StandardScaler fit on train"},
        "accuracy_threshold": "decision_function = 0 (sklearn predict); not tuned",
        "tolerance_vs_audit": TOL,
    }
    print(save("phase1_audit", config, metrics))

    print(f"\n[B] nz={block_b['params']}")
    for name, r in block_b["sets"].items():
        flag = "" if "vs_audit" not in r else ("ok" if r["vs_audit"]["within_tol"] else "MISMATCH")
        print(f"  {name:22s} AUC {r['auc']:.4f}  EER {r['eer_pct']:5.2f}%  ACC {r['acc_pct']:5.2f}%  {flag}")
    for fname, rows in block_c.items():
        print(f"[C] {fname}")
        for r in rows:
            a = r["vs_audit"]
            print(f"  C={r['C']:<6} nz={r['nonzero_weights']:3d} (audit {a['audit_nonzero_weights']:3d})  "
                  f"AUC {r['auc']:.4f}  EER {r['eer_pct']:5.2f}%  ACC {r['acc_pct']:5.2f}%  "
                  f"{'ok' if a['within_tol'] else 'MISMATCH'}")
    print(metrics["reproduced"], f"{metrics['runtime_s']}s")


if __name__ == "__main__":
    main()
