"""Phase 6: acoustic robustness on one fixed eval subset + the QDC ablation. Design pre-declared in docs/PROGRESS.md.

  python scripts/phase6_robustness.py subset <LA root>    (stratified 10,000-utterance subset -> data/subsets/)
  python scripts/phase6_robustness.py extract <LA root>   (one embedding file per condition; resumable)
  python scripts/phase6_robustness.py eval                (every head x every condition, one time)

Noise is seeded per utterance, so every '10dB_*' condition starts from the identical noisy waveform and differs
only in the denoiser. Heads are trained on clean train and tuned on clean dev only (nothing is adapted to noise).
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hqcnn.backbone import embed_files, load_backbone
from hqcnn.data import EMB_DIR, load, read_protocol
from hqcnn.features import lite_features
from hqcnn.heads import MLPHead, QuantumHead, prepare
from hqcnn.metrics import bootstrap_eer_ci, eer, summary
from hqcnn.noise import QDC, add_awgn, add_reverb, wiener
from hqcnn.results import RESULTS, ROOT, run_info, save
from hqcnn.train import scores

sys.path.insert(0, str(ROOT / "scripts"))
from phase4_torch_baselines import CONFIGS  # noqa: E402

N_SUBSET, SUBSET_SEED = 10_000, 0
SUBSET = ROOT / "data" / "subsets" / "noise_subset.csv"
EMB = EMB_DIR / "phase6"
BATCH = 16
QDC_SHOTS = 1024  # as the paper states (the original code's default was 128)


def _utt(path):
    return int(Path(path).stem.split("_")[-1])


def _awgn(snr):
    return lambda w, p: add_awgn(w, snr, np.random.default_rng([_utt(p), snr]))


def _qdc(**kw):
    q = QDC(shots=QDC_SHOTS, **kw)
    noisy = _awgn(10)
    return lambda w, p: q(noisy(w, p), torch.Generator(device="cuda").manual_seed(_utt(p)))


CONDITIONS = {  # name -> (transform or None, description)
    "clean": (None, "no degradation"),
    "awgn_0dB": (_awgn(0), "AWGN 0 dB"),
    "awgn_5dB": (_awgn(5), "AWGN 5 dB"),
    "awgn_10dB": (_awgn(10), "AWGN 10 dB (= QDC ablation d, no denoising)"),
    "awgn_20dB": (_awgn(20), "AWGN 20 dB"),
    "reverb": (lambda w, p: add_reverb(w, np.random.default_rng([_utt(p), 1000])), "synthetic reverb RT60 0.3 s"),
    "10dB_wiener": (lambda w, p: wiener(_awgn(10)(w, p)), "AWGN 10 dB + scipy Wiener (default window)"),
    "10dB_qdc": (_qdc(), "AWGN 10 dB + QDC as in the paper (gate strength 0.9, tilt 0.3) - ablation a"),
    "10dB_qdc_tilt_only": (_qdc(strength=0.0), "QDC with the gate fixed at 0.5 (Q_STRENGTH=0) - ablation b"),
    "10dB_qdc_gate_only": (_qdc(bias_tilt=0.0), "QDC without the tilt (Q_BIAS_TILT=0) - ablation c"),
    "10dB_qdc_gain_only": (_qdc(strength=0.0, bias_tilt=0.0), "constant mask 0.45 (no gate, no tilt): gain control"),
}


def do_subset(la_root):
    rows = read_protocol(la_root, "eval")
    _, ye, ids = load("eval")
    assert [r[0] for r in rows] == list(ids) and [r[2] for r in rows] == list(ye), "protocol != saved eval order"
    att = np.array([r[1] for r in rows])
    idx, _ = train_test_split(np.arange(len(rows)), train_size=N_SUBSET, stratify=att, random_state=SUBSET_SEED)
    idx = np.sort(idx)
    SUBSET.parent.mkdir(parents=True, exist_ok=True)
    with open(SUBSET, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["eval_row", "utt_id", "attack", "label"])
        w.writerows([int(i), rows[i][0], rows[i][1], rows[i][2]] for i in idx)
    counts = {a: int((att[idx] == a).sum()) for a in sorted(set(att))}
    print(SUBSET, counts)
    print(save("phase6/subset", {"n": N_SUBSET, "stratify": "attack (bonafide '-' + A07-A19)",
                                 "seed": SUBSET_SEED, "file": "data/subsets/noise_subset.csv",
                                 "sha256": hashlib.sha256(SUBSET.read_bytes()).hexdigest()}, {"counts": counts}))


def read_subset():
    with open(SUBSET, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["eval_row"]) for r in rows]), [r["utt_id"] for r in rows], np.array(
        [int(r["label"]) for r in rows])


def do_extract(la_root):
    print(run_info())
    rows_idx, utts, y = read_subset()
    path_of = {r[0]: r[3] for r in read_protocol(la_root, "eval")}
    paths = [path_of[u] for u in utts]
    ssl, aasist = load_backbone()
    EMB.mkdir(parents=True, exist_ok=True)
    for name, (tf, desc) in CONDITIONS.items():
        out = EMB / f"{name}.npy"
        if out.exists():
            print(name, "done, skipping")
            continue
        t0, Z = time.time(), []
        for j in range(0, len(paths), BATCH):
            Z.append(embed_files(paths[j:j + BATCH], ssl, aasist, transform=tf))
            if (j // BATCH) % 125 == 0:
                print(f"  {name} {j + BATCH}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
        Z = np.concatenate(Z)
        assert Z.shape == (len(paths), 160) and np.isfinite(Z).all()
        metrics = {"n": len(Z), "seconds": time.time() - t0}
        np.save(out, Z)  # saved before the check so a failed check leaves the evidence on disk
        if name == "clean":  # same pipeline as Phase 2: must match the saved eval embeddings of these rows
            Xe, _, _ = load("eval")
            ref = Xe[rows_idx]
            cos = (Z * ref).sum(1) / (np.linalg.norm(Z, axis=1) * np.linalg.norm(ref, axis=1))
            q = {"min": float(cos.min()), "p01": float(np.quantile(cos, 0.01)), "median": float(np.median(cos))}
            metrics["cosine_vs_saved_eval"] = q
            # a few files are rounding-sensitive (TF32 on/off moves different files to ~0.995; docs/PROGRESS.md)
            assert q["median"] > 0.99999 and q["p01"] > 0.999 and q["min"] > 0.99, f"clean re-extraction mismatch: {q}"
        metrics["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        print(name, metrics, save(f"phase6/extract_{name}", {"condition": name, "description": desc,
                                                              "subset": "data/subsets/noise_subset.csv",
                                                              "qdc_shots": QDC_SHOTS, "la_root": str(la_root)}, metrics))


def heads():
    """label -> (n_params, [(seed, score_fn(X) -> scores, clean-dev EER threshold)])."""
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    out = {}
    for label, name in [("quantum L4_shared (dev-selected)", "L4_shared"),
                        ("quantum L2_shared_frozen (untrained original circuit)", "L2_shared_frozen")]:
        rec = json.loads((RESULTS / "phase3" / f"{name}.json").read_text())
        runs = []
        for r in rec["metrics"]["seeds"]:
            h = QuantumHead(**rec["config"]["head"]).cuda()
            h.load_state_dict(torch.load(RESULTS / "raw" / "phase3" / f"{name}_lr{r['lr']}_seed{r['seed']}.pt",
                                         weights_only=True))
            runs.append((r["seed"], lambda X, h=h: scores(h, prepare(X)), r["dev_eer_threshold"]))
        out[label] = (rec["metrics"]["n_trainable"], runs)
    torch_runs = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "phase4_torch").glob("*.json")}
    best = min(torch_runs, key=lambda k: torch_runs[k]["metrics"]["dev_eer_mean"])
    sc = StandardScaler().fit(Xtr)  # train only, as in Phase 4
    for label, name in [("classical linear_tile (logistic, same input)", "linear_tile"),
                        (f"classical {best} (dev-selected torch)", best)]:
        hid, kind = CONFIGS[name]
        tf = prepare if kind == "tile" else (lambda X: torch.as_tensor(sc.transform(X), dtype=torch.float32,
                                                                         device="cuda"))
        rec, runs = torch_runs[name], []
        for r in rec["metrics"]["seeds"]:
            h = MLPHead(hid).cuda()
            h.load_state_dict(torch.load(RESULTS / "raw" / "phase4" / f"{name}_lr{r['lr']}_seed{r['seed']}.pt",
                                         weights_only=True))
            runs.append((r["seed"], lambda X, h=h, tf=tf: scores(h, tf(X)), r["dev_eer_threshold"]))
        out[label] = (rec["metrics"]["n_trainable"], runs)
    l1 = json.loads((RESULTS / "phase4_l1_curves.json").read_text())["metrics"]
    for label, key, fmap in [("L1 logistic, raw embedding", "raw_scaled", sc.transform),
                             ("L1 logistic, _LiteVQC features (classical)", "lite_vqc", lite_features)]:
        C, Ftr, runs, nz = l1[key]["dev_selected_C"], fmap(Xtr), [], []
        for seed in range(5):  # refit on train exactly as in Phase 4 (deterministic at tol=1e-6)
            m = LogisticRegression(l1_ratio=1, solver="liblinear", class_weight="balanced", C=C, tol=1e-6,
                                   max_iter=100_000, random_state=seed).fit(Ftr, ytr)
            _, thr = eer(ydev, m.decision_function(fmap(Xdev)), return_threshold=True)
            runs.append((seed, lambda X, m=m, fmap=fmap: m.decision_function(fmap(X)), thr))
            nz.append(int((m.coef_ != 0).sum()) + int(m.intercept_[0] != 0))
        out[f"{label} (C={C})"] = (float(np.mean(nz)), runs)
    return out


def do_eval():
    print(run_info())
    _, _, y = read_subset()
    missing = [c for c in CONDITIONS if not (EMB / f"{c}.npy").exists()]
    assert not missing, f"extract these conditions first: {missing}"
    X = {c: np.load(EMB / f"{c}.npy") for c in CONDITIONS}
    table = {}
    for label, (n_params, runs) in heads().items():
        table[label] = {"n_trainable": n_params, "conditions": {}}
        for c, Xc in X.items():
            per, S = [], []
            for seed, fn, thr in runs:
                s = fn(Xc)
                S.append(s)
                per.append({"seed": seed, **summary(y, s, (s >= thr).astype(int))})
            cell = {k: {"mean": float(np.mean([r[k] for r in per])), "std": float(np.std([r[k] for r in per], ddof=1))}
                    for k in ("eer", "auc", "acc")}
            cell["eer"]["ci95_bootstrap"] = list(bootstrap_eer_ci(y, np.stack(S)))
            table[label]["conditions"][c] = {**cell, "per_seed": per}
            print(f"{label[:44]:44s} {c:20s} EER {100 * cell['eer']['mean']:6.2f} ± {100 * cell['eer']['std']:.2f}%  "
                  f"CI [{100 * cell['eer']['ci95_bootstrap'][0]:.2f}, {100 * cell['eer']['ci95_bootstrap'][1]:.2f}]  "
                  f"AUC {cell['auc']['mean']:.4f}  ACC {100 * cell['acc']['mean']:.2f}%", flush=True)
    config = {"subset": "data/subsets/noise_subset.csv", "conditions": {c: d for c, (_, d) in CONDITIONS.items()},
              "accuracy_threshold": "each model's clean-dev EER threshold", "qdc_shots": QDC_SHOTS,
              "eer": "mean ± std over 5 seeds; ci95 = utterance bootstrap of the seed-mean EER (1000 resamples)"}
    print(save("phase6_robustness", config, table))


if __name__ == "__main__":
    {"subset": do_subset, "extract": do_extract, "eval": do_eval}[sys.argv[1]](*sys.argv[2:])
