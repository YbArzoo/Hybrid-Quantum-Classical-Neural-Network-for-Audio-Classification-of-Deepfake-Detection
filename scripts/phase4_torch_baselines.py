"""Phase 4: classical torch heads trained exactly like the Phase 3 quantum heads (same fit, lr grid, seeds).

  python scripts/phase4_torch_baselines.py sweep   (train + dev only; resumable per config)
  python scripts/phase4_torch_baselines.py eval    (one-time eval of every config; dev thresholds)

Inputs: 'scaled' = StandardScaler fit on train only (the natural classical input); 'tile' = the quantum head's
per-tile standardised input (same information as the circuit sees: each tile's mean and scale removed).
"""
import json
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from hqcnn.data import load
from hqcnn.heads import MLPHead, n_trainable, prepare
from hqcnn.metrics import summary
from hqcnn.results import RESULTS, run_info, save
from hqcnn.train import scores, sweep

CONFIGS = {"linear_tile": (0, "tile")} | {f"{'linear' if h == 0 else f'mlp{h}'}_scaled": (h, "scaled")
                                          for h in range(7)}
LRS, SEEDS = [3e-3, 1e-2, 3e-2], [0, 1, 2, 3, 4]
TRAIN = dict(epochs=60, batch=512, patience=8)  # identical to Phase 3
OUT, RAW = RESULTS / "phase4_torch", RESULTS / "raw" / "phase4"


def inputs(kind, Xtr, *others):
    if kind == "tile":
        return [prepare(X) for X in (Xtr, *others)]
    sc = StandardScaler().fit(Xtr)
    return [torch.as_tensor(sc.transform(X), dtype=torch.float32, device="cuda") for X in (Xtr, *others)]


def do_sweep():
    print(run_info())
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    for name, (h, kind) in CONFIGS.items():
        if (OUT / f"{name}.json").exists():
            print(name, "done, skipping")
            continue
        print(name, flush=True)
        Ztr, Zdev = inputs(kind, Xtr, Xdev)
        m = sweep(lambda: MLPHead(h).cuda(), (Ztr, ytr, Zdev, ydev), lrs=LRS, seeds=SEEDS,
                  weights_prefix=RAW / name, **TRAIN)
        m["n_trainable"] = n_trainable(MLPHead(h))
        config = {"head": {"hidden": h, "activation": "tanh"}, "input": kind, "train": TRAIN, "lrs": LRS,
                  "optimizer": "Adam", "loss": "BCE, pos_weight = n_bonafide/n_spoof",
                  "selection": "lr by seed-0 dev EER; checkpoint by best dev EER epoch", "precision": "float32"}
        print(f"  -> {name}: dev EER {100 * m['dev_eer_mean']:.3f} ± {100 * m['dev_eer_std']:.3f}%  "
              f"params {m['n_trainable']}", "->", save(f"phase4_torch/{name}", config, m))


def do_eval():
    print(run_info())
    sweep_res = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    assert set(sweep_res) == set(CONFIGS), "run the sweep for every config first"
    Xtr, _, _ = load("train")
    Xe, ye, _ = load("eval")
    table = {}
    for name, rec in sweep_res.items():
        h, kind = CONFIGS[name]
        _, Ze = inputs(kind, Xtr, Xe)  # scaler refit on train: deterministic, identical to the sweep's
        runs = []
        for r in rec["metrics"]["seeds"]:
            head = MLPHead(h).cuda()
            head.load_state_dict(torch.load(RAW / f"{name}_lr{r['lr']}_seed{r['seed']}.pt", weights_only=True))
            s = scores(head, Ze)
            runs.append({"seed": r["seed"], **summary(ye, s, (s >= r["dev_eer_threshold"]).astype(int))})
        table[name] = {"n_trainable": rec["metrics"]["n_trainable"], "dev_eer_mean": rec["metrics"]["dev_eer_mean"],
                       "eval": {k: {"mean": float(np.mean([r[k] for r in runs])),
                                    "std": float(np.std([r[k] for r in runs], ddof=1))} for k in ("eer", "auc", "acc")},
                       "per_seed": runs, "source": f"results/phase4_torch/{name}.json"}
        e = table[name]["eval"]
        print(f"{name:14s} params {table[name]['n_trainable']:4d}  dev EER {100 * table[name]['dev_eer_mean']:.3f}%  "
              f"eval EER {100 * e['eer']['mean']:.3f} ± {100 * e['eer']['std']:.3f}%  AUC {e['auc']['mean']:.4f}")
    print(save("phase4_torch_eval", {"accuracy_threshold": "each model's dev EER threshold"}, table))


if __name__ == "__main__":
    {"sweep": do_sweep, "eval": do_eval}[sys.argv[1]]()
