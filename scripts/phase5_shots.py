"""Phase 5: shot-noise robustness (replaces the hardware section). Design pre-declared in docs/PROGRESS.md.

  python scripts/phase5_shots.py train   (shot-aware training of the dev-selected config; train + dev only)
  python scripts/phase5_shots.py eval    (every head x every shot count, dev threshold per shot count; then plot)
  python scripts/phase5_shots.py plot

Finite shots: each tile circuit is measured `shots` times on all 8 wires (multinomial over the 256 basis-state
probabilities, exactly what hardware returns); <Z_w> = mean of the +-1 outcomes. No device noise is modelled.
"""
import json
import sys

import numpy as np
import torch

from hqcnn.data import load
from hqcnn.heads import QuantumHead, n_trainable, prepare
from hqcnn.metrics import eer, summary
from hqcnn.results import FIGURES, RESULTS, run_info, save
from hqcnn.train import scores, sweep

SHOTS = [128, 512, 1024, 4096, None]  # None = analytic
DRAWS = 5  # independent shot draws per model seed
TRAIN_SHOTS = [128, 1024]
LRS, SEEDS = [3e-3, 1e-2, 3e-2], [0, 1, 2, 3, 4]
TRAIN = dict(epochs=60, batch=512, patience=8)  # identical to Phase 3
OUT, RAW = RESULTS / "phase5", RESULTS / "raw" / "phase5"
# analytic-trained heads from Phase 3: the dev-selected one, the original architecture trained, the untrained circuit
PHASE3 = ["L4_shared", "L2_shared", "L2_shared_frozen"]


def do_train():
    print(run_info())
    Xtr, ytr, _ = load("train")
    Xdev, ydev, _ = load("dev")
    data = (prepare(Xtr), ytr, prepare(Xdev), ydev)
    cfg = json.loads((RESULTS / "phase3" / "L4_shared.json").read_text())["config"]["head"]
    for S in TRAIN_SHOTS:
        name = f"L4_shared_train{S}"
        if (OUT / f"{name}.json").exists():
            print(name, "done, skipping")
            continue

        def make():
            h = QuantumHead(**cfg).cuda()
            h.shots = S  # sampled forward in training and in the dev early-stopping score
            return h

        print(name, flush=True)
        m = sweep(make, data, lrs=LRS, seeds=SEEDS, weights_prefix=RAW / name, **TRAIN)
        m["n_trainable"] = n_trainable(QuantumHead(**cfg))
        config = {"head": cfg, "train_shots": S, "train": TRAIN, "lrs": LRS, "optimizer": "Adam",
                  "loss": "BCE, pos_weight = n_bonafide/n_spoof", "gradient": "straight-through (analytic) gradient",
                  "selection": "lr by seed-0 dev EER; checkpoint by best dev EER epoch, dev scored with the same shots",
                  "precision": "float32"}
        print(f"  -> {name}: dev EER {100 * m['dev_eer_mean']:.3f} ± {100 * m['dev_eer_std']:.3f}%", "->",
              save(f"phase5/{name}", config, m))


def models():
    """name -> (head config, [(seed, weights path)], source json)."""
    out = {}
    for name, d in [(n, RESULTS / "phase3") for n in PHASE3] + [(f"L4_shared_train{S}", OUT) for S in TRAIN_SHOTS]:
        rec = json.loads((d / f"{name}.json").read_text())
        raw = RESULTS / "raw" / d.name
        out[name] = (rec["config"]["head"], [(r["seed"], raw / f"{name}_lr{r['lr']}_seed{r['seed']}.pt")
                                             for r in rec["metrics"]["seeds"]], f"results/{d.name}/{name}.json")
    return out


def do_eval():
    print(run_info())
    Xd, yd, _ = load("dev")
    Xe, ye, _ = load("eval")
    Zd, Ze = prepare(Xd), prepare(Xe)
    table = {}
    for name, (cfg, weights, src) in models().items():
        head = QuantumHead(**cfg).cuda()
        rows = {}
        for S in SHOTS:
            per_seed = []
            for seed, path in weights:
                head.load_state_dict(torch.load(path, weights_only=True))
                head.shots = S
                draws = []
                for d in range(DRAWS if S else 1):  # analytic is deterministic
                    torch.manual_seed(100_000 + 1000 * d + seed)
                    sd, se = scores(head, Zd), scores(head, Ze)
                    _, thr = eer(yd, sd, return_threshold=True)  # threshold from dev at the same shot count
                    draws.append(summary(ye, se, (se >= thr).astype(int)))
                per_seed.append({"seed": seed, **{k: float(np.mean([r[k] for r in draws])) for k in ("eer", "auc", "acc")},
                                 "eer_draw_std": float(np.std([r["eer"] for r in draws], ddof=1)) if S else 0.0,
                                 "draws": draws})
            agg = {k: {"mean": float(np.mean([r[k] for r in per_seed])),
                       "std": float(np.std([r[k] for r in per_seed], ddof=1))} for k in ("eer", "auc", "acc")}
            agg["eer_shot_draw_std_mean"] = float(np.mean([r["eer_draw_std"] for r in per_seed]))
            rows[str(S or "analytic")] = {**agg, "per_seed": per_seed}
            print(f"{name:22s} shots {str(S or 'analytic'):>8s}  eval EER {100 * agg['eer']['mean']:.3f} ± "
                  f"{100 * agg['eer']['std']:.3f}% (draw std {100 * agg['eer_shot_draw_std_mean']:.3f})  "
                  f"AUC {agg['auc']['mean']:.4f}  ACC {100 * agg['acc']['mean']:.2f}%", flush=True)
        table[name] = {"n_trainable": n_trainable(head), "source": src, "by_shots": rows}
    config = {"shots": [str(s or "analytic") for s in SHOTS], "draws_per_model_seed": DRAWS,
              "sampling": "multinomial over 256 basis states per tile circuit, all 8 wires measured together",
              "draw_seed": "torch.manual_seed(100000 + 1000*draw + model_seed), dev then eval scored",
              "eer": "per model seed: mean over draws; reported mean ± std over the 5 model seeds",
              "accuracy_threshold": "dev EER threshold computed at the same shot count and draw",
              "device_noise": "none (shot noise only)"}
    print(save("phase5_eval", config, table))
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.loads((RESULTS / "phase5_eval.json").read_text())["metrics"]
    style = {"L4_shared": ("#257de0", "o", "L4 shared, analytic training (dev-selected)"),
             "L4_shared_train128": ("#00b894", "^", "L4 shared, trained with 128 shots"),
             "L4_shared_train1024": ("#f47230", "s", "L4 shared, trained with 1024 shots"),
             "L2_shared": ("#ee7fac", "v", "L2 shared, analytic training (original architecture)"),
             "L2_shared_frozen": ("#f2a600", "D", "L2 untrained circuit (original method)")}
    keys = ("128", "512", "1024", "4096", "analytic")
    xs = [128, 512, 1024, 4096, 16384]  # analytic drawn at the right edge
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#6b6b6b", "xtick.color": "#6b6b6b",
                         "ytick.color": "#6b6b6b", "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    lines = [["model", "shots", "eval_eer_pct_mean", "eval_eer_pct_std", "shot_draw_std_pct", "auc", "acc_pct"]]
    for j, (name, (c, m, label)) in enumerate(style.items()):
        rows = [r[name]["by_shots"][k] for k in keys]
        dodge = 2 ** (0.06 * (j - 2))  # small x offset so overlapping series stay visible
        y, e = [100 * q["eer"]["mean"] for q in rows], [100 * q["eer"]["std"] for q in rows]
        ax.errorbar([x * dodge for x in xs], y, yerr=e, color=c, marker=m, ms=6, lw=1.5, capsize=2, elinewidth=1, mec="white",
                    mew=0.8, label=f"{label} ({r[name]['n_trainable']} params)")
        for k, q in zip(keys, rows):
            lines.append([name, k, f"{100 * q['eer']['mean']:.3f}", f"{100 * q['eer']['std']:.3f}",
                          f"{100 * q['eer_shot_draw_std_mean']:.3f}", f"{q['auc']['mean']:.4f}",
                          f"{100 * q['acc']['mean']:.2f}"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, list(keys))
    ax.minorticks_off()
    ax.set_xlabel("Measurement shots per tile circuit (20 circuits per utterance)")
    ax.set_ylabel("Eval EER (%), mean ± std over 5 seeds")
    ax.set_title("ASVspoof 2019 LA eval: EER vs shots (simulated shot noise, no device noise)", fontsize=9.5,
                 loc="left")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig_dir = FIGURES
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"eer_vs_shots.{ext}", dpi=200)
    (fig_dir / "eer_vs_shots.csv").write_text("\n".join(",".join(l) for l in lines) + "\n", encoding="utf-8")
    print("wrote", fig_dir / "eer_vs_shots.pdf")


if __name__ == "__main__":
    {"train": do_train, "eval": do_eval, "plot": plot}[sys.argv[1]]()
