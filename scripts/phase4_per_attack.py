"""Phase 4: per-attack eval EER (A07-A19: all bonafide vs that attack's spoofs), mean ± std over 5 seeds.

Usage: python scripts/phase4_per_attack.py <LA root>
Models (all chosen without eval): dev-selected quantum head (Phase 3), the frozen-theta circuit, logistic on the
circuit's per-tile input, and the dev-selected classical torch head. Writes results/phase4_per_attack.json.
"""
import json
import sys

import numpy as np
import torch

from hqcnn.data import load, read_protocol
from hqcnn.heads import MLPHead, QuantumHead, prepare
from hqcnn.metrics import eer
from hqcnn.results import RESULTS, run_info, save
from hqcnn.train import scores

sys.path.insert(0, str(RESULTS.parent / "scripts"))
from phase4_torch_baselines import CONFIGS, inputs  # noqa: E402


def main(la_root):
    print(run_info())
    Xtr, _, _ = load("train")
    Xe, ye, ids = load("eval")
    attack_of = {r[0]: r[1] for r in read_protocol(la_root, "eval")}
    att = np.array([attack_of[i] for i in ids])
    p3 = json.loads((RESULTS / "phase3_eval.json").read_text())["config"]["selected"]
    torch_runs = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "phase4_torch").glob("*.json")}
    best_classical = min(torch_runs, key=lambda k: torch_runs[k]["metrics"]["dev_eer_mean"])
    models = {f"quantum_{p3} (dev-selected)": ("p3", p3), "quantum_L2_shared_frozen": ("p3", "L2_shared_frozen"),
              "classical_linear_tile": ("p4", "linear_tile"), f"classical_{best_classical} (dev-selected)": ("p4", best_classical)}
    out = {}
    for label, (phase, name) in models.items():
        if phase == "p3":
            rec = json.loads((RESULTS / "phase3" / f"{name}.json").read_text())
            make, Z, raw = (lambda: QuantumHead(**rec["config"]["head"]).cuda()), prepare(Xe), RESULTS / "raw" / "phase3"
        else:
            rec = torch_runs[name]
            h, kind = CONFIGS[name]
            make, Z, raw = (lambda: MLPHead(h).cuda()), inputs(kind, Xtr, Xe)[1], RESULTS / "raw" / "phase4"
        per = {a: [] for a in sorted(set(att) - {"-"})}
        for r in rec["metrics"]["seeds"]:
            head = make()
            head.load_state_dict(torch.load(raw / f"{name}_lr{r['lr']}_seed{r['seed']}.pt", weights_only=True))
            s = scores(head, Z)
            for a in per:
                m = (att == "-") | (att == a)
                per[a].append(eer(ye[m], s[m]))
        out[label] = {a: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for a, v in per.items()}
        print(label, " ".join(f"{a}:{100 * v['mean']:.2f}" for a, v in out[label].items()), flush=True)
    print(save("phase4_per_attack", {"la_root": str(la_root), "models": {k: v[1] for k, v in models.items()},
                                     "definition": "EER of all eval bonafide vs one attack's spoofs"}, out))


if __name__ == "__main__":
    main(sys.argv[1])
