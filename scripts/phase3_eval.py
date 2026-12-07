"""Phase 3: one-time eval of every trained config from phase3_sweep.py (PLAN rule 2: once per config).

Nothing here feeds back into selection: the selected config is the lowest dev-EER one, fixed before eval is
loaded; accuracy uses each model's own dev EER threshold. Writes results/phase3_eval.json.
"""
import json

import numpy as np
import torch

from hqcnn.data import load
from hqcnn.heads import QuantumHead, prepare
from hqcnn.metrics import bootstrap_eer_ci, summary
from hqcnn.results import RESULTS, run_info, save
from hqcnn.train import scores

RAW = RESULTS / "raw" / "phase3"


def main():
    print(run_info())
    sweep = {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / "phase3").glob("*.json"))}
    assert sweep, "run scripts/phase3_sweep.py first"
    selected = min(sweep, key=lambda k: sweep[k]["metrics"]["dev_eer_mean"])  # decided on dev, before eval
    print("selected on dev:", selected)

    Xe, ye, _ = load("eval")
    Ze = prepare(Xe)
    table, sel_scores = {}, None
    for name, rec in sweep.items():
        cfg, m = rec["config"]["head"], rec["metrics"]
        runs, S = [], []
        for r in m["seeds"]:
            head = QuantumHead(**cfg).cuda()
            head.load_state_dict(torch.load(RAW / f"{name}_lr{r['lr']}_seed{r['seed']}.pt", weights_only=True))
            s = scores(head, Ze)
            S.append(s)
            runs.append({"seed": r["seed"], **summary(ye, s, (s >= r["dev_eer_threshold"]).astype(int))})
        agg = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs], ddof=1)))
               for k in ("eer", "auc", "acc")}
        table[name] = {"n_trainable": m["n_trainable"], "dev_eer_mean": m["dev_eer_mean"],
                       "eval": {k: {"mean": v[0], "std": v[1]} for k, v in agg.items()}, "per_seed": runs,
                       "source": f"results/phase3/{name}.json"}
        if name == selected:
            sel_scores = np.stack(S)
        print(f"{name:22s} params {m['n_trainable']:4d}  dev EER {100 * m['dev_eer_mean']:.3f}%  "
              f"eval EER {100 * agg['eer'][0]:.3f} ± {100 * agg['eer'][1]:.3f}%  AUC {agg['auc'][0]:.4f}  "
              f"ACC {100 * agg['acc'][0]:.2f}%", flush=True)
    lo, hi = bootstrap_eer_ci(ye, sel_scores)
    table[selected]["eval"]["eer_ci95_bootstrap"] = [lo, hi]
    print(f"selected {selected}: eval EER 95% CI [{100 * lo:.3f}, {100 * hi:.3f}]%")
    config = {"selection": "lowest mean dev EER across 5 seeds", "selected": selected,
              "accuracy_threshold": "each model's dev EER threshold", "bootstrap": "1000 utterance resamples, seed 0"}
    print(save("phase3_eval", config, table))


if __name__ == "__main__":
    main()
