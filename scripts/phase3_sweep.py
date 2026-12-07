"""Phase 3: train quantum heads, select on dev only. Eval is not loaded here.

For every config: pick the learning rate on dev with seed 0, then train seeds 0-4 at that rate.
Writes results/phase3/<config>.json (skips configs already done, so it resumes) and the trained weights
to results/raw/phase3/<config>_seed<k>.pt for the one-time eval in phase3_eval.py.
"""
import numpy as np
import torch

from hqcnn.data import load
from hqcnn.heads import QuantumHead, n_trainable, prepare
from hqcnn.metrics import eer, summary
from hqcnn.results import RESULTS, run_info, save
from hqcnn.train import fit, scores

CONFIGS = [dict(layers=L, per_tile=pt, learn_scale=ls) for L in (1, 2, 3, 4)
           for pt in (False, True) for ls in (False, True)]
CONFIGS.append(dict(layers=2, train_theta=False))  # original circuit, theta frozen: untrained control
LRS = [3e-3, 1e-2, 3e-2]
SEEDS = [0, 1, 2, 3, 4]
TRAIN = dict(epochs=60, batch=512, patience=8)
RAW = RESULTS / "raw" / "phase3"


def name_of(cfg):
    return (f"L{cfg['layers']}_{'tile' if cfg.get('per_tile') else 'shared'}"
            f"{'_scale' if cfg.get('learn_scale') else ''}{'_frozen' if cfg.get('train_theta') is False else ''}")


def run(cfg, lr, seed, data):
    Ztr, ytr, Zdev, ydev = data
    torch.manual_seed(seed)
    head = QuantumHead(**cfg).cuda()
    r = fit(head, Ztr, ytr, Zdev, ydev, seed=seed, lr=lr, **TRAIN)
    s = scores(head, Zdev)
    e, thr = eer(ydev, s, return_threshold=True)
    RAW.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), RAW / f"{name_of(cfg)}_lr{lr}_seed{seed}.pt")
    print(f"  lr={lr} seed={seed} dev EER {100 * e:.3f}%  epoch {r['best_epoch']}/{r['epochs_run']}  "
          f"{r['train_seconds']:.0f}s", flush=True)
    return {"lr": lr, "seed": seed, "dev_eer": e, "dev_auc": summary(ydev, s)["auc"], "dev_eer_threshold": thr,
            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "train_seconds": r["train_seconds"],
            "history": r["history"]}


def main():
    print(run_info())
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    data = (prepare(Xtr), ytr, prepare(Xdev), ydev)
    for cfg in CONFIGS:
        name = name_of(cfg)
        if (RESULTS / "phase3" / f"{name}.json").exists():
            print(name, "done, skipping")
            continue
        print(name, flush=True)
        lr_runs = {lr: run(cfg, lr, 0, data) for lr in LRS}
        best_lr = min(LRS, key=lambda lr: lr_runs[lr]["dev_eer"])
        seeds = [lr_runs[best_lr]] + [run(cfg, best_lr, s, data) for s in SEEDS[1:]]
        e = np.array([r["dev_eer"] for r in seeds])
        metrics = {"n_trainable": n_trainable(QuantumHead(**cfg)), "chosen_lr": best_lr,
                   "dev_eer_mean": float(e.mean()), "dev_eer_std": float(e.std(ddof=1)),
                   "dev_auc_mean": float(np.mean([r["dev_auc"] for r in seeds])),
                   "lr_search_seed0": {str(lr): lr_runs[lr]["dev_eer"] for lr in LRS}, "seeds": seeds}
        config = {"head": cfg, "train": TRAIN, "optimizer": "Adam", "loss": "BCE, pos_weight = n_bonafide/n_spoof",
                  "selection": "lr by seed-0 dev EER; checkpoint by best dev EER epoch", "lrs": LRS,
                  "theta_init": "uniform(-0.1, 0.1)", "precision": "float32", "train_data": "train", "tune_data": "dev"}
        print(f"  -> {name}: dev EER {100 * e.mean():.3f} ± {100 * e.std(ddof=1):.3f}%  params {metrics['n_trainable']}",
              "->", save(f"phase3/{name}", config, metrics))


if __name__ == "__main__":
    main()
