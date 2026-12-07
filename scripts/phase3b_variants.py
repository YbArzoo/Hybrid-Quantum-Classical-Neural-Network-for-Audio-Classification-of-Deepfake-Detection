"""Phase 3b: the pre-declared extra quantum variants (see docs/PROGRESS.md, 2026-12-07 'Phase 3b pre-declaration').

  python scripts/phase3b_variants.py sweep   (train + dev only, resumable; same procedure as Phase 3)
  python scripts/phase3b_variants.py eval    (each variant scored on eval once; overall quantum selection)

Variants: shared theta, L in {2, 3, 4} x {data re-uploading, RZ, both}. The overall quantum headline is the lowest
mean dev EER across all Phase 3 + 3b trained quantum configs (rule fixed before this script ran).
"""
import json
import sys

import numpy as np
import torch

from hqcnn.data import load
from hqcnn.heads import QuantumHead, n_trainable, prepare
from hqcnn.metrics import bootstrap_eer_ci, summary
from hqcnn.results import RESULTS, run_info, save
from hqcnn.train import scores, sweep

CONFIGS = {f"L{L}_shared_{tag}": dict(layers=L, reupload=re, rz=rz) for L in (2, 3, 4)
           for tag, re, rz in (("reupload", True, False), ("rz", False, True), ("reupload_rz", True, True))}
LRS, SEEDS = [3e-3, 1e-2, 3e-2], [0, 1, 2, 3, 4]
TRAIN = dict(epochs=60, batch=512, patience=8)  # identical to Phase 3
OUT, RAW = RESULTS / "phase3b", RESULTS / "raw" / "phase3b"


def do_sweep():
    print(run_info())
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    data = (prepare(Xtr), ytr, prepare(Xdev), ydev)
    for name, cfg in CONFIGS.items():
        if (OUT / f"{name}.json").exists():
            print(name, "done, skipping")
            continue
        print(name, flush=True)
        m = sweep(lambda: QuantumHead(**cfg).cuda(), data, lrs=LRS, seeds=SEEDS, weights_prefix=RAW / name, **TRAIN)
        m["n_trainable"] = n_trainable(QuantumHead(**cfg))
        config = {"head": cfg, "train": TRAIN, "lrs": LRS, "optimizer": "Adam",
                  "loss": "BCE, pos_weight = n_bonafide/n_spoof", "theta_phi_init": "uniform(-0.1, 0.1)",
                  "selection": "lr by seed-0 dev EER; checkpoint by best dev EER epoch", "precision": "float32"}
        print(f"  -> {name}: dev EER {100 * m['dev_eer_mean']:.3f} ± {100 * m['dev_eer_std']:.3f}%  "
              f"params {m['n_trainable']}", "->", save(f"phase3b/{name}", config, m))


def do_eval():
    print(run_info())
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    assert set(runs) == set(CONFIGS), "run the sweep for every variant first"
    p3 = {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / "phase3").glob("*.json"))}
    trained = {k: v for k, v in {**p3, **runs}.items() if v["config"]["head"].get("train_theta", True)}
    overall = min(trained, key=lambda k: trained[k]["metrics"]["dev_eer_mean"])  # dev only, before eval is loaded
    print("overall dev-selected quantum config:", overall, f"(out of {len(trained)} trained configs)")

    Xe, ye, _ = load("eval")
    Ze = prepare(Xe)
    table, sel_scores = {}, None
    for name, rec in runs.items():
        out, S = [], []
        for r in rec["metrics"]["seeds"]:
            head = QuantumHead(**rec["config"]["head"]).cuda()
            head.load_state_dict(torch.load(RAW / f"{name}_lr{r['lr']}_seed{r['seed']}.pt", weights_only=True))
            s = scores(head, Ze)
            S.append(s)
            out.append({"seed": r["seed"], **summary(ye, s, (s >= r["dev_eer_threshold"]).astype(int))})
        table[name] = {"n_trainable": rec["metrics"]["n_trainable"], "dev_eer_mean": rec["metrics"]["dev_eer_mean"],
                       "eval": {k: {"mean": float(np.mean([r[k] for r in out])),
                                    "std": float(np.std([r[k] for r in out], ddof=1))} for k in ("eer", "auc", "acc")},
                       "per_seed": out, "source": f"results/phase3b/{name}.json"}
        if name == overall:
            sel_scores = np.stack(S)
        e = table[name]["eval"]
        print(f"{name:20s} params {table[name]['n_trainable']:4d}  dev EER {100 * table[name]['dev_eer_mean']:.3f}%  "
              f"eval EER {100 * e['eer']['mean']:.3f} ± {100 * e['eer']['std']:.3f}%  AUC {e['auc']['mean']:.4f}",
              flush=True)
    if sel_scores is not None:  # the overall pick is a 3b variant: give it the headline CI too
        lo, hi = bootstrap_eer_ci(ye, sel_scores)
        table[overall]["eval"]["eer_ci95_bootstrap"] = [lo, hi]
        print(f"overall selected {overall}: eval EER 95% CI [{100 * lo:.3f}, {100 * hi:.3f}]%")
    config = {"overall_selection": "lowest mean dev EER over all trained Phase 3 + 3b quantum configs",
              "overall_selected": overall, "n_trained_quantum_configs": len(trained),
              "accuracy_threshold": "each model's dev EER threshold"}
    print(save("phase3b_eval", config, table))


if __name__ == "__main__":
    {"sweep": do_sweep, "eval": do_eval}[sys.argv[1]]()
