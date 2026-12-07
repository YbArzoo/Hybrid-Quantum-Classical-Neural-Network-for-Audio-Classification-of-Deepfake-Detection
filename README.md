# HQCNN audio deepfake detection: corrected re-evaluation

A re-evaluation of the hybrid quantum-classical head for ASVspoof 2019 LA spoofing detection. An audit found that the
originally reported numbers came from a classical fallback (`_LiteVQC`), not from a quantum circuit. This repository
recomputes every result with a real (simulated) quantum circuit, verified against PennyLane, and compares it with
classical heads trained the same way.

**All final numbers: [`docs/RESULTS.md`](docs/RESULTS.md).** Each table links the JSON file it was generated from.

## What is evaluated
- Backbone (frozen): XLS-R 300M + W2V-AASIST, 160-D utterance embeddings.
- Quantum head: 20 tiles × 8 qubits, RY layers with CNOT rings, ⟨Z⟩ read-out. Exact statevector simulation in
  torch, tested against PennyLane `default.qubit` (`tests/test_circuits.py`).
- Baselines: logistic and small MLP heads trained identically, and sparse (L1) read-outs on fixed feature maps.
- Protocol: train on train, tune and threshold on dev, report on eval; 5 seeds (0-4), mean ± std; trainable
  parameter counts include biases.
- Robustness: AWGN, reverb, Wiener and the quantum STFT denoiser (QDC) with ablations, on one fixed eval subset.
- Shot noise: finite-shot sampling of the circuit instead of the hardware experiment (no device-noise model).

## Setup
Python 3.11. Install the pinned packages (`requirements.txt`, the install command is on its first line), then
`pip install -e .`. A CUDA GPU is required: a missing GPU, PennyLane or other package raises an error, with no silent
fallback.

Data that is not in the repository: the ASVspoof 2019 LA audio, the backbone checkpoint
(`checkpoints/best_w2v_model.pth`) and the embeddings (`data/embeddings/`). Their sha256 values are listed in
`results/inputs_manifest.json`.

## Reproduce
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -LaRoot <ASVspoof 2019 LA folder>
```
This reruns every experiment from the frozen embeddings into `rerun/` (about 4.5 h on an RTX 3060), regenerates
the figures and `RESULTS.md`, and diffs them against the committed ones. Each phase script can also be run on its
own (see the docstring at the top of each file in `scripts/`). Run the tests with `python -m pytest`.

## Layout
- `src/hqcnn/`: circuits, heads, training, metrics, backbone, noise and QDC, provenance (`results.py`).
- `scripts/phaseN_*.py`: one script per phase; `scripts/freeze.py` writes the manifest and the report.
- `results/`: one JSON per result (config, seed, git commit, package versions). `figures/`: PDF/PNG plus CSV data.
- `docs/commit_map.csv`: the history was rewritten once to remove tool trailers; `git_commit` in `results/*.json` is the
  old hash, mapped here to the current one.
- `docs/PLAN.md`: plan and rules; `docs/PROGRESS.md`: dated log, including the pre-declarations made before
  each experiment.
