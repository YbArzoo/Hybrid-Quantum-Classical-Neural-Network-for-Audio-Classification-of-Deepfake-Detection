# QCNN_fixed — Rework Plan for the HQCNN Audio Deepfake Paper

**Project:** Hybrid Quantum-Classical Neural Network for Audio Classification of Deepfake Detection
**Authors:** Y.B. Arzoo, P.B., R.M., J.N. (BRAC University / United International University, Dhaka)
**Target journal:** Array (Elsevier), transferred from *Measurement* (manuscript ARRAY-D-26-08959). The submission is **on hold** until this rework is finished.
**Working folder:** `Z:\BRAC\ALL BRAC STUFF\QCNN CODE\QCNN_fixed`
**Machine:** Windows, NVIDIA RTX 3060 (12 GB), 32 GB RAM

This file is the single source of truth for the rework.

---

## 1. Why we are redoing this (audit findings, 7 Dec 2026)

An audit of the original code (GitHub: `YbArzoo/Hybrid-Quantum-Classical-Neural-Network-for-Audio-Classification-of-Deepfake-Detection`) and the saved embeddings found the problems below. All of them were reproduced exactly. The audit scripts and their full output are in `docs/reference/`.

1. **The reported results came from a classical fallback, not a quantum circuit.**
   `q_eval_pqc_v3.py` silently switches to `_LiteVQC` (a numpy function: random orthonormal matrix, then `tanh(cos(.))`) when PennyLane fails to import. The saved model `vqc_compact_inferpack_new.joblib` reproduces the paper's numbers **exactly** on `_LiteVQC` features: AUC 0.9979, EER 2.09%, ACC 94.84%. It also reproduces every row of Table 2. On real quantum-circuit features, the same model gives AUC 0.078 and ACC 31.7%.
2. **The quantum circuit was never trained.** θ is drawn once, `default_rng(688).uniform(-0.1, 0.1, (2, 8))`, and never updated. The only trained parameters are the weights of a classical sklearn L1 logistic regression.
3. **The "IBM hardware" result is invalid.** In `evaluate_ibmq_hardware.py`, the line `pqc_ibm.dev = dev_ibm` has no effect, so the circuit ran on the local simulator. The ~36% accuracy came from feeding real-circuit features into a model trained on `_LiteVQC` features. The IBM account has since been cancelled. **Decision: the hardware section is dropped.**
4. **The classical ablation (54 params, EER 1.04%) was trained and tested on the eval set.** It used an 80/20 split of eval because its training file was missing, so it can't be compared with anything.
5. **Table 2 compared different subsets.** "10dB, no intervention" was measured on all 71,237 utterances, while QDC, Wiener and reverb were measured on the first 2,000 only.
6. **The QDC gain partly comes from classical code.** The quantum gate gives one scalar per frame. Frequency shaping comes from a hand-set classical tilt `bias = 0.9 - 0.3*f` plus a sigmoid gate and a clamp to [0.25, 1]. Code defaults to 128 shots (the paper says 1024). The CNOT order is `cx(0,1)` then `cx(1,0)` (the paper says CNOT(0,1) twice).
7. **The paper's descriptions don't match the data.** The embeddings are **160-D**, not 128-D, so the circuit runs **20 tiles × 8 qubits**. The paper also mixes up the names "PQC v3" and "v5".

**Real-circuit numbers from the audit** (untrained circuit, L1 read-out with C=0.5, train on ASVspoof train, test on full eval):
clean AUC 0.9916, EER 2.64%, ACC 94.27%, 18 non-zero weights. With the real circuit, the QDC *lowered* AUC on the 2,000-utterance 10dB subset (0.8560 → 0.8264).

**Fair comparison** (same train/eval data): a classical L1 logistic regression on the raw 160-D embeddings reaches AUC 0.9966 / EER 2.71% with 15 weights. **At matched sparsity, the untrained quantum feature map has no advantage.**

---

## 2. Goal of the rework

Produce an **honest, reproducible** study that answers:

> Does a **trained** parameterised quantum circuit head, on top of a frozen Wav2Vec2-AASIST backbone, give a better accuracy-per-parameter trade-off than matched classical heads for audio deepfake detection, and how robust is it to shot noise and acoustic noise?

A negative or "comparable" answer is acceptable and publishable if it's reported honestly. **Never tune the method or the claims to force a positive result.**

---

## 3. Ground rules (apply in every session)

1. **No silent fallbacks.** If PennyLane, CUDA or any dependency is missing, the code must **raise an error**. It must never quietly switch to an approximation. Log the PennyLane version, device name and torch/CUDA version at the start of every run.
2. **Data splits are sacred.**
   - Train on the ASVspoof 2019 LA **train** partition (25,380 utterances).
   - Choose every hyperparameter (C, λ, layers, learning rate, epochs, threshold) on the **dev** partition (24,844 utterances).
   - Touch the **eval** partition (71,237 utterances) only for the final reported numbers, once per configuration.
   - Never fit a scaler, a threshold or a model on eval data.
3. **Every reported number is traceable.** Each experiment writes a JSON to `results/` containing the config, seed, git commit hash, timestamp, package versions and metrics. `docs/RESULTS.md` maps every number in the paper to its JSON file.
4. **Fixed seeds and multiple runs.** Use seeds `[0, 1, 2, 3, 4]`. Report mean ± std. For headline EERs, also give 95% bootstrap confidence intervals.
5. **Count parameters honestly.** Count every trained parameter: circuit θ, read-out weights **and biases**, plus any trainable scaling. Report trainable-head parameters and frozen-backbone parameters separately.
6. **Compare like with like.** Every baseline gets the same data, the same training budget and the same hyperparameter search on dev as the quantum model.
7. **Same subset for every condition.** Every noise condition (clean, AWGN levels, reverb, Wiener, QDC variants) is evaluated on the **same** utterance list, saved as a CSV in `data/subsets/`.
8. **Verify the simulator.** If we use a custom torch statevector simulator for speed, it must match PennyLane `default.qubit` to within 1e-6 on at least 1,000 random inputs and parameters. Add this as a test in `tests/`.
9. **Don't edit the old code.** `QCNN-main_old` and the GitHub repo are read-only references. All new code lives in `QCNN_fixed`.
10. **Log progress.** At the end of each session, append to `docs/PROGRESS.md`: what was done, the results (with paths), problems hit, and the next step.

---

## 4. Existing assets (read-only)

| Asset | Location | Notes |
|---|---|---|
| Saved embeddings (zip) | `Z:\BRAC\ALL BRAC STUFF\QCNN CODE\QCNN-main_old\QCNN\all_embeddings.zip` | 160-D, float32, chunked `Z_*.npy` / `y_*.npy` files, loaded in **sorted filename order** (see `docs/reference/qsim.py`) |
| — `train_embeddings/` | inside zip | 25,380 utts (2,580 bonafide / 22,800 spoof) |
| — `eval_embeddings/` | inside zip | 71,237 utts (7,355 bonafide / 63,882 spoof) |
| — `noisy_eval_embeddings_10dB/` | inside zip | full eval at 10 dB AWGN |
| — `noisy_eval_embeddings_{0,5,20}dB/`, `reverb_`, `wiener_`, `10dB_QDC/` | inside zip | **first 2,000** eval utts only (236 bonafide / 1,764 spoof) |
| Old artifacts + backbone checkpoint | `...\QCNN-main_old\QCNN\artifacts,checkpoints,figures.zip` | contains `checkpoints/best_w2v_model.pth` and the old `_LiteVQC`-trained inferpack (**don't reuse its numbers**) |
| Original code | GitHub repo above | reference for the backbone (`cnn_adapter.py`, `model.py`, `extract_*_embeddings.py`, `asvspoof_dataset.py`, `noise_transforms.py`, `quantum_stft_denoiser.py`) |
| Audit scripts | `docs/reference/qsim.py`, `analysis.py`, `analysis_output.txt` | an exact numpy re-implementation of the original circuit, plus the audit |

Label convention in the saved data: **0 = bonafide, 1 = spoof**.

**Missing and needed:**
- **dev-partition embeddings.** They have to be extracted with the same backbone.
- **ASVspoof 2019 LA audio and protocol files** (for dev extraction and the noise/QDC experiments).
  - The original runs (paths like `E:\T2430422\Main Code\...` in the old repo) were done on a **university lab PC that is no longer available**. Any path starting with `E:\T2430422` in the old code is dead.
  - As of 7 Dec 2026, the user is downloading the **LA folder only** (no PA) from the Kaggle mirror "ASVspoof 2019 Dataset" (Awsaf), which mirrors the official Edinburgh DataShare release. **Ask the user for the final local path** before Phase 2. Do not download anything yourself.
  - **Check the download before using it** (Phase 2): it must contain `ASVspoof2019_LA_train/flac` (25,380 files), `ASVspoof2019_LA_dev/flac` (24,844), `ASVspoof2019_LA_eval/flac` (71,237) and `ASVspoof2019_LA_cm_protocols/` (`ASVspoof2019.LA.cm.train.trn.txt`, `.dev.trl.txt`, `.eval.trl.txt`). Assert that the protocol label counts match §4 (train 2,580/22,800; eval 7,355/63,882).
  - Because the saved embeddings were made on a different machine, the Phase 2 re-extraction check is essential. It proves that this audio copy, the backbone checkpoint and the preprocessing reproduce the saved embeddings. If it fails, stop and report to the user before extracting anything else.
  - Keep the dataset **outside** `QCNN_fixed` (or gitignored). Never commit audio.

---

## 5. Target folder layout

```
QCNN_fixed/
├── README.md                 # how to reproduce everything
├── environment.yml / requirements.txt   # pinned versions
├── configs/                  # one YAML per experiment
├── data/
│   ├── embeddings/           # unzipped train/dev/eval/noisy embeddings (gitignored)
│   └── subsets/              # utterance lists for noise experiments (CSV)
├── src/hqcnn/
│   ├── data.py               # loading, splits, subsets (asserts sizes and label counts)
│   ├── circuits.py           # PennyLane circuits + verified torch statevector simulator
│   ├── heads.py              # quantum head, classical baselines
│   ├── train.py              # training loop (BCE + optional L1), early stopping on dev
│   ├── metrics.py            # EER, AUC, min t-DCF optional, bootstrap CIs, per-attack EER
│   ├── backbone.py           # Wav2Vec2-AASIST embedding extraction (from old cnn_adapter)
│   ├── noise.py              # AWGN, reverb, Wiener
│   └── qdc.py                # quantum STFT denoiser + ablation switches
├── scripts/                  # thin CLIs: extract, train, evaluate, sweep, plot
├── tests/                    # simulator-vs-PennyLane, metric sanity, data integrity
├── results/                  # JSON per run (never edited by hand)
├── figures/
└── docs/
    ├── PLAN.md               # this file
    ├── PROGRESS.md           # session log
    ├── RESULTS.md            # final tables + mapping to JSON
    └── reference/            # audit scripts and output
```

---

## 6. Phases

### Phase 0 — Setup
- Create a conda/venv environment with Python 3.11, PyTorch with CUDA (check `torch.cuda.is_available()` on the RTX 3060), `pennylane`, `scikit-learn`, `numpy`, `scipy`, `soundfile`, `librosa`, `transformers`, `pyyaml`, `matplotlib` and `pytest`. Pin the versions.
- `git init`, add a `.gitignore` (data, embeddings, checkpoints, `results/raw`).
- Unzip the embeddings into `data/embeddings/`. Write `src/hqcnn/data.py`, which **asserts** the shapes and label counts listed in §4.
- Create `docs/PROGRESS.md`.
- **Done when:** the environment works, the GPU is visible, and the data loads with the asserts passing.

### Phase 1 — Reproduce the audit (sanity baseline)
- Port `docs/reference/qsim.py` into `src/hqcnn/circuits.py` (original untrained circuit: angle encoding with per-tile standardisation and `x·π/4` clipped to ±π/2, merged `RY(x+θ₀)`, CNOT ring, `RY(θ₁)`, CNOT ring, `⟨Zᵢ⟩`).
- Test it: it must match PennyLane `default.qubit` exactly.
- Reproduce the real-circuit audit numbers (clean AUC ≈ 0.9916, EER ≈ 2.64%, 18 weights at C=0.5) and the classical numbers. Save them to `results/phase1_audit.json`.
- **Done when:** the audit numbers are reproduced inside the new codebase.

### Phase 2 — Dev embeddings and data integrity
- Port the backbone loading and extraction from the old repo (`cnn_adapter.py`, `model.py`, `extract_eval_embeddings.py`) into `src/hqcnn/backbone.py`, using `best_w2v_model.pth`.
- **Check first:** re-extract ~200 **train** utterances and confirm they match the saved train embeddings (cosine similarity ≈ 1). This proves the backbone and preprocessing are identical.
- Extract the **dev** partition (24,844 utts) and save it in the same format.
- **Done when:** the dev embeddings exist and the re-extraction check passes.

### Phase 3 — Actually train the quantum circuit (core experiment)
Build a **trainable** quantum head in PyTorch:
- Input: 160-D embedding → 20 tiles × 8 qubits. Make the angle encoding a configurable choice: keep the per-tile standardisation, or add a learnable input scaling.
- Circuit: angle encoding → L variational layers (`RY` per qubit, optionally `RZ`; CNOT ring). Test L = 1, 2, 3, 4. Options: θ **shared** across tiles, or **per-tile** θ. Optionally add data re-uploading.
- Read-out: ⟨Zᵢ⟩ from all tiles → linear layer → logit.
- Training: train **θ and the read-out jointly** with class-balanced BCE (+ optional L1 on the read-out for sparsity). Use Adam, early stopping on dev EER, and seeds 0–4.
- For speed, use the verified torch statevector simulator (8 qubits = 256 amplitudes, batched on the GPU). Use PennyLane (`TorchLayer` or parameter-shift on a sample) to confirm the gradients match.
- Track: dev/eval EER, AUC, ACC, the **total trainable parameter count**, and training time.
- **Done when:** there's a table of trained-circuit configurations vs parameter count on dev, the best few are evaluated once on eval, and everything has 5 seeds.

### Phase 4 — Fair baselines at matched parameter budgets
Same data, same dev-based tuning, same seeds:
1. L1 logistic regression on the raw 160-D embedding (sweep C → curve of #non-zero weights vs EER).
2. **Untrained** quantum feature map (the original method, done properly) + L1 read-out.
3. A **classical random-feature map** with the same shape (random projection → cos/tanh) + L1 read-out. This is the honest control for "quantum feature map".
4. The `_LiteVQC` function, labelled clearly as a *classical quantum-inspired* control.
5. A tiny classical MLP whose parameter count matches the trained quantum head.
6. The trained quantum head from Phase 3.

- Produce the key figure: **EER (and AUC) vs number of trainable parameters**, all methods on one plot, mean ± std over seeds.
- Add per-attack EER (A07–A19) for the best models.
- **Done when:** `results/phase4_*.json` and `figures/params_vs_eer.pdf` exist.

### Phase 5 — Shot-noise robustness (replaces the hardware section)
- Evaluate the trained head with finite shots: 128, 512, 1024, 4096, and analytic.
- Optional: **shot-aware training** (inject sampling noise during training) and compare.
- Optional: simulate device noise with a realistic noise model (for example, a qiskit-aer noise model or PennyLane `default.mixed` with depolarising and readout noise). Clearly label it as **simulated**.
- **Done when:** there's a curve of accuracy/EER vs shots, with and without shot-aware training.

### Phase 6 — Acoustic robustness and an honest QDC study
Needs audio and the GPU.
- Build a **stratified subset** (e.g. 5,000 eval utterances, every attack type represented, fixed seed). Save it to `data/subsets/noise_subset.csv`. Use the **same subset for every condition**.
- Conditions: clean; AWGN at 0/5/10/20 dB; reverb (RT60 0.3 s); 10 dB + Wiener; 10 dB + QDC.
- **QDC ablations** (essential):
  a. QDC as in the paper (quantum gate + tilt).
  b. **Tilt only**: quantum gate replaced by a constant (`Q_STRENGTH=0` gives gate = 0.5).
  c. Quantum gate only, with no tilt (`Q_BIAS_TILT=0`).
  d. No denoising.
  e. Optionally, a QDC with **trained** parameters.
- Use the same shot count as the paper states (or report the shot count used). Match the code to the paper's CNOT order, or correct the paper.
- Evaluate the classical and quantum heads from Phases 3–4 on every condition.
- **Done when:** there's one robustness table where every row uses the same subset, plus the QDC ablation table.

### Phase 7 — Freeze results
- Rerun the final configurations from clean code using a single command (`scripts/run_all.ps1` or `make`).
- Write `docs/RESULTS.md` with all the final tables, each number linked to its JSON file.
- Regenerate every figure with scripts. Update the GitHub repo README so it matches the paper exactly.
- **Done when:** a fresh run reproduces `docs/RESULTS.md`.

### Phase 8 — Rewrite the paper (with the user)
- Rewrite around what the results actually show. Describe the circuit exactly: tiles, qubits, layers, trained vs fixed parameters, total parameter counts.
- Replace Table 1 (fair, matched-budget comparison), Table 2 (same-subset robustness + QDC ablation) and Table 3 (shot-noise study instead of hardware).
- Remove: the hardware claims, "state-of-the-art" claims, and any claim the results don't support.
- Fix: 160-D (not 128-D), parameter counts, Figure 1 labels, the CNOT description and the PQC naming.
- Update the Generative AI declaration so it honestly describes how AI tools were used.
- Draft a cover letter that tells the editor the results were recomputed after an implementation error was found. **The user and co-authors decide whether to resubmit to Array or elsewhere.**

---

## 7. Decision points (stop and ask the user)

- **Before Phase 2:** ask for the local path of the downloaded ASVspoof 2019 LA folder, then run the integrity checks in §4.
- **After Phase 4:** show the parameters-vs-EER plot. If the trained quantum head does not beat matched classical baselines, discuss how to frame the paper (e.g. an honest benchmark or negative result) before writing.
- **Before Phase 6:** confirm the subset size and the runtime budget. The QDC runs a circuit per STFT frame and can be slow.
- **Before Phase 8:** agree on the final claims with the user and supervisors.

---

## 8. Known pitfalls

- Chunk files must be loaded in the **same sorted order** for `Z_*` and `y_*`. Assert the label counts after loading.
- The ASVspoof eval set is about 90% spoof. **Accuracy depends heavily on the threshold**, so use EER/AUC (and optionally min t-DCF) as the main metrics, and choose any decision threshold on **dev**.
- `class_weight='balanced'` and the decision threshold change accuracy a lot. Report the threshold used and where it came from.
- An sklearn `liblinear` L1 fit can zero the intercept; count it if it's non-zero.
- Windows paths contain spaces (`ALL BRAC STUFF`). Always quote them.
- Long GPU jobs: save checkpoints, and make scripts resumable.
- Never use eval data in any step that influences model choice.
