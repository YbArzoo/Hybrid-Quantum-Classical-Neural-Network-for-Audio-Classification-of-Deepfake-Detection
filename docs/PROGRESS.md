# Progress log

## 2026-12-07 — Audit (done before this folder existed)
- Audited the original GitHub code and the saved embeddings. Findings and numbers are in `docs/PLAN.md` §1.
- The audit scripts and their full output are saved in `docs/reference/`:
  - `qsim.py`: an exact numpy re-implementation of the original 8-qubit circuit (matches the PennyLane `default.qubit` output exactly).
  - `analysis.py`: reproduces the paper's tables from `_LiteVQC`, the real-circuit results and the fair sweep.
  - `analysis_output.txt`: the output.
  - Note: these scripts use temporary paths (`/tmp/emb`, `/tmp/ck`, `/tmp/repo/r`). Adapt the paths when porting them.
- Decisions: the Array submission is on hold; the hardware section is dropped; the circuit will actually be trained.
- The old lab PC (`E:\T2430422`) is no longer available. The user is downloading the ASVspoof 2019 LA folder (LA only) from the Kaggle mirror. Ask for its path before Phase 2.
- **Next step:** Phase 0 (setup). Phases 0–1 only need the saved embeddings, not the audio.

## 2026-12-07 — Phase 0: setup (done)
- **Environment:** `.venv` (Python 3.11.18, made with `uv`, because conda isn't installed). Pinned versions are in `requirements.txt`, and the reinstall command is in its first line. Key versions: torch 2.14.1+cu126 (CUDA available, RTX 3060 visible), pennylane 0.45.1, numpy 2.4.6, scikit-learn 1.9.1, transformers 5.26.0. `pip install -e .` via `pyproject.toml`, so `import hqcnn` works.
- **Git:** `git init` on branch `main`. `.gitignore` covers `.venv`, `data/embeddings`, audio, checkpoints and `results/raw`. **Nothing is committed yet**: the user decides when. Phase 1 JSONs need a git hash, so make the first commit before Phase 1 runs.
- **Data:** `all_embeddings.zip` is extracted (read-only source) to `data/embeddings/`. The old zip `artifacts,checkpoints,figures.zip` is not extracted yet; Phase 2 needs it for `best_w2v_model.pth`.
- **`src/hqcnn/data.py`:** `load(name) -> (X, y, ids)`. It asserts the shape (N,160), the label counts from PLAN §4, finite values, unique IDs, and, for every noisy set, that its labels equal the first N eval labels. `dev` is listed with the official counts (2,548 / 22,296) and raises `FileNotFoundError` until Phase 2.
- **Tests:** `tests/test_data.py` has 11 tests, all passing (`.venv/Scripts/python.exe -m pytest -q tests`).
- **Notes for later phases:**
  - Chunks are paired by **numeric** chunk index (0,1,2,…,10), not by text sort (0,1,10,…) as in `docs/reference/qsim.py`. Both pair Z and y the same way, so the audit metrics don't change, but row order now matches extraction order: noisy row i = eval row i.
  - `files_*_chunk_*.json` (train/eval only) gives an utterance ID per row (`LA_T_…`, `LA_E_…`), which per-attack EER needs. The noisy sets have no ID files; they're aligned with eval by row.
  - `best_w2v_model.pth` is only 1.9 MB, so the Wav2Vec2 weights are probably downloaded from HuggingFace at load time. That's a large-model download: **ask the user before Phase 2**.
- **Next step:** Phase 1. Port `qsim.py` into `src/hqcnn/circuits.py`, add a PennyLane-equivalence test, add a results-JSON writer (config, seed, git hash, versions), and reproduce the audit numbers into `results/phase1_audit.json`.

## 2026-12-07 — Phase 1: audit reproduced (done, with small documented differences)
- **Commits:** `14d8fd2` (Phase 0), `f0eb3a6` (simulator, metrics, results writer), `94e2538` (fit over solver seeds), `4739db7` (EER fix). `results/phase1_audit.json` was made from `4739db7` with a clean tree.
- **`src/hqcnn/circuits.py`:** a torch port of `qsim.py` (float64, GPU, differentiable; any number of RY layers). `qfeatures(X, theta, device='cuda')` raises if CUDA is missing. `THETA_AUDIT` is the original fixed θ (`default_rng(688)`).
  - It matches PennyLane `default.qubit` to < 1e-6 on 1,000 random (input, θ) pairs for L = 1, 2, 3 (PLAN rule 8), matches the audit's `qsim.qfeatures` to < 1e-6 on real train embeddings, and gradients reach θ (`tests/test_circuits.py`).
- **`src/hqcnn/metrics.py`:** `eer`, `summary`. **Bug found in the audit's EER:** `roc_curve` with the default `drop_intermediate=True` can skip the FPR=FNR crossing (it returned 0.0 on a toy case whose true EER is 0.25). Fixed: keep every ROC point and average FPR and FNR at the crossing. Measured effect on the Phase 1 sets is ≤ 0.08 pp (largest on 10dB_QDC), so the audit's EERs stand. Tests are in `tests/test_metrics.py`.
- **`src/hqcnn/results.py`:** `save(name, config, metrics, seed)` writes `results/<name>.json` with the git commit, dirty flag, timestamp and versions, and refuses to overwrite. `run_info()` is printed at the start of each run.
- **`scripts/phase1_audit.py` → `results/phase1_audit.json`** (36 s). It runs blocks [B] and [C] of `analysis.py` with liblinear solver seeds 0–4.
  - Untrained real circuit, C=0.5, clean eval: **AUC 0.9914 ± 0.0000, EER 2.64 ± 0.01%, ACC 94.28%, 19–22 non-zero weights, intercept zero** (audit: 0.9916 / 2.64% / 94.27% / 18).
  - The same model on the 10dB first 2,000 gives AUC 0.8573 and on 10dB+QDC 0.8282, confirming that QDC lowers AUC with the real circuit. Reverb 0.6689, Wiener 0.8432.
  - Fair sweep at matched sparsity: classical L1 on the raw 160-D input beats the untrained circuit (for example C=0.01: classical AUC 0.9964 / EER 2.75% with 13–17 weights; quantum 0.9781 / 4.37% with 5).
  - **86/91 audit values reproduced** (inside the seed range, widened by the metric resolution: AUC 1e-3; EER max(0.1, 100/n_bonafide) pp; ACC max(0.1, 100/n) pp). The 5 misses: four non-zero counts off by 1–2 ([B] 19–22 vs 18; classical C=0.008 13–16 vs 17; C=0.02 16–19 vs 15; quantum C=0.5 19–22 vs 18) and classical C=0.01 ACC 93.98% vs 94.13%.
  - Why: the features are identical, but liblinear L1 visits coordinates in random order, stops at tol=1e-4 after about 14 iterations, and the audit used `random_state=None`. Train row order is identical to the audit's (6 chunks). Spread over 10 seeds: non-zero 19–22, reverb EER 35.17–36.02%.
  - Block [D] (fits on eval) is deliberately not rerun. Block [A] (`_LiteVQC`) is postponed to Phase 4, where it's needed as a control; it needs `_LiteVQC` from the GitHub repo.
- **Issues / notes for later:**
  - **Counting L1 non-zero weights depends on the solver.** For Phase 4's parameter axis, use a tighter `tol`, or a solver that converges fully (e.g. `saga`, tighter tol), or report the spread over seeds. Otherwise the x-axis is noise at the ±2-weight level.
  - Accuracies here use sklearn's default threshold 0, not tuned. Real runs must take the threshold from dev.
  - sklearn 1.9 deprecates `penalty=`; use `l1_ratio=1` (verified to give identical coefficients).
- **Next step:** Phase 2 is a decision point (PLAN §7). Ask the user for the local path of the ASVspoof 2019 LA download, and whether downloading the HuggingFace Wav2Vec2 weights is OK (the 1.9 MB checkpoint probably doesn't contain them). Then run the §4 integrity checks.

## 2026-12-07 — Phase 2: code ready, waiting on dataset path + XLS-R download (commit `28d52fe`)
- Cloned the original GitHub repo (read-only, shallow) to the session scratchpad to port the backbone.
- **Which recipe made the saved embeddings:** the repo has two that conflict. `cnn_adapter.py` uses hidden_states[5], repeat-pad and one 4.04 s crop; `extract_eval_embeddings.py` uses last_hidden_state, zero-pad, 4 s windows with a 2 s hop, mean over windows. The saved files are named `Z_eval_classical_chunk_*`, which matches `extract_eval_embeddings.py`, and `train_cnn_backbone.py` also trains on last_hidden_state with zero-pad to 64,000 samples, so we follow `extract_eval_embeddings.py`. The re-extraction check will confirm it.
- **Backbone facts:** `best_w2v_model.pth` is a W2V-AASIST **state_dict** (449,312 tensor values incl. BN buffers; 447,242 trainable params), sha256 `4c7bef94…79cd9`, identical to the GitHub copy. XLS-R 300M (`facebook/wav2vec2-xls-r-300m`, ~1.3 GB) comes from HuggingFace. The checkpoint was chosen by **training loss** (no dev/eval leakage), but the backbone **was trained on the train partition**, so train embeddings are in-sample for the backbone: expect train to look easier than dev/eval.
- The original training dataset silently returned zeros for unreadable files, and the original extraction silently skipped them. The saved counts match the protocol, so no files were skipped; our code raises instead.
- **New:** `src/hqcnn/w2vaasist.py` (verbatim architecture; strict state_dict load OK), `src/hqcnn/backbone.py`, `data.read_protocol`, `scripts/phase2_check_la.py` (counts, labels, attacks, flac presence, saved ids/labels vs protocol → `results/phase2_la_integrity.json`), `scripts/phase2_extract.py` (`check`: 200 train utts vs saved, min cosine ≥ 0.999 → `results/phase2_reextract_check.json`; `extract`: dev in protocol order, resumable, gated on the check). `tests/test_backbone.py`; 22 tests pass. pytest temp dir set to `.pytest_tmp` (the sandbox blocks the default).
- **Blocked:** (1) the XLS-R download was refused by the tool permission system: the user must allow it or run it themselves; (2) LA path not given yet (download was at 78% at the time).
- **Next step:** with the LA path P: `python scripts/phase2_check_la.py P`, then `python scripts/phase2_extract.py check P`, then (only if passed) `... extract P`.

## 2026-12-07 — Phase 2 done, Phase 3 done (trained circuit)
- **Phase 2:** LA at `D:\BRACU\ALL BRAC STUFF\THESIS\AVS Spoof LA\LA` (official Edinburgh DataShare release).
  - `results/phase2_la_integrity.json`: all counts, labels and attacks match; saved train/eval embeddings match the protocol in ids, labels **and order**. The dev/eval flac folders also contain 142/696 ASV enrollment files (`LA_*_A*`, listed in the ASV `.trn` protocols); they're ignored, and anything else would fail.
  - `results/phase2_reextract_check.json`: 200 train utts re-embedded, cosine min 0.99945, median 0.9999998, max relative L2 error 3.3% (GPU rounding plus top-k graph pooling). **Passed.**
  - `results/phase2_extract_dev.json`: dev 24,844 (2,548/22,296) in protocol order, 20 min at ~21 utt/s.
- **Phase 3 sweep** (`scripts/phase3_sweep.py`, all 17 configs at commit `c1010e9`, clean): QuantumHead (θ + read-out trained jointly, Adam, balanced BCE, early stop on dev EER, lr ∈ {3e-3, 1e-2, 3e-2} chosen on seed 0, then seeds 0–4). Per-config JSONs are in `results/phase3/`, weights in `results/raw/phase3/`.
  - Dev EER is 0.45–0.60% for every trained config, inside seed noise (one bonafide utt = 0.04 pp). The frozen-θ control is 0.68 ± 0.14%.
- **Phase 3 eval** (`scripts/phase3_eval.py` → `results/phase3_eval.json`, every config scored once):
  - **Dev-selected: L4_shared (193 params): eval EER 2.61 ± 0.04%, 95% bootstrap CI [2.44, 2.80]%, AUC 0.9972.**
  - Frozen-θ control (161 params, original circuit): eval EER 3.14 ± 0.57%, AUC 0.9916. So training θ lowers EER by ~0.5 pp and cuts the seed variance.
  - All trained configs: eval EER 2.52–3.10%. More parameters (per-tile θ, learned scale, up to 961) give at most ~0.1 pp. The best on eval, L4_tile_scale at 2.52%, was **not** dev-selected and must not be the headline.
  - Dev ranking predicts eval ranking poorly: dev has the same attacks as train (A01–A06), eval has unseen attacks A07–A19.
  - **ACC ≈ 89–90% at the dev EER threshold, roughly the all-spoof rate (89.7%).** Diagnosis (L4_shared seed 0): the dev threshold of 3.33 gives eval FPR 0.23% but FNR 11.6%; eval's own EER threshold is −4.79. Unseen attacks score as much less "spoof". Report ACC with this explanation, or prefer EER/AUC. Don't tune the threshold on eval.
  - For context only (not a fair comparison yet): the Phase 1 classical L1 logistic on the raw embedding reached eval EER 2.3–2.75% with 15–35 weights. Phase 4 has to settle this with the same pipeline.
- Tests: dev added to `tests/test_data.py`; 30 pass.
- **Next step:** Phase 4. Classical heads through the same torch pipeline (logistic on the standardised 160-D input, small MLPs at matched parameter counts, random-feature map with the same shape, `_LiteVQC` control), same dev tuning and seeds. Then the params-vs-EER figure, then the PLAN §7 decision point with the user.

## 2026-12-07 — Phase 4: fair baselines (done) → PLAN §7 decision point
- **New code:** `features.py` (`lite_features` = the original `_LiteVQC`; **verified exact**: the paper's saved model gives AUC 0.9979 / EER 2.09% / ACC 94.84% on it; `rff_features`), `heads.MLPHead`, `train.sweep` (the Phase 3 procedure for any head). Scripts: `phase4_torch_baselines.py`, `phase4_l1_curves.py`, `phase4_per_attack.py`, `phase4_plot.py`. 34 tests pass.
- **L1 stability fixed:** liblinear `tol=1e-6` makes the non-zero count seed-independent (default tol: 22–33 weights at the same C; tol 1e-6: 14).
- **Classical torch heads, same procedure as Phase 3** (`results/phase4_torch_eval.json`, commit `697c059`):
  - **Logistic on the circuit's own per-tile-standardised input: 161 params, eval EER 2.34 ± 0.07%** (dev 0.39%, the best dev of every head).
  - Logistic on the globally scaled input: 3.47%. Tiny MLPs (163–973 params): 2.74–4.18%. Dev-selected classical: mlp6_scaled, 2.95 ± 0.27%.
- **L1 curves** (`results/phase4_l1_curves.json`, commit `4d68732`; 10 C × 5 seeds; dev-selected C):
  - `_LiteVQC` (classical) 26 params **2.05%**; raw embedding 21–22 params 2.28%; RFF 22–29 params 2.64 ± 0.31%; untrained quantum circuit 21–24 params 2.75 ± 0.10%.
  - `_LiteVQC`'s dev optimum is at the grid edge (C=1.0).
- **Per-attack EER** (`results/phase4_per_attack.json`): A10 is the hardest attack for every model (7.3–14.0%). Training θ halves the frozen circuit's A10 EER (14.0 → 7.9%). The matched logistic is lowest or equal-lowest on most attacks.
- **Figure:** `figures/params_vs_eer.pdf/.png`, with the table view in `figures/params_vs_eer.csv`.
- **Conclusion so far:** under identical data, tuning and seeds, the trained quantum head (dev-selected: 193 params, 2.61%) is beaten by classical heads at every budget. Examples: a 161-param logistic on the same input gets 2.34%, and ~21-param L1 heads on the raw embedding get 2.28%. Training θ helps relative to the untrained circuit (3.14% → 2.61%, mostly on A10), but the gain comes with ~10× the parameters of sparse classical heads that do better. The per-tile standardisation (the circuit's input encoding) explains most of what the quantum head achieves.
- **Next step:** PLAN §7 decision point with the user: how to frame the paper (honest benchmark / negative result). Then Phase 5 (shot noise) and Phase 6 (acoustic robustness, needs a subset-size and runtime decision).

## 2026-12-07 — Phase 3b pre-declaration (written and committed BEFORE any variant was trained)
- PLAN §7 decision after Phase 4: the user chose **"try a few more quantum variants first"**.
- **The variant set, fixed now:** shared θ, L ∈ {2, 3, 4} × {data re-uploading (encoding angles added again in every layer), RZ after every non-final RY layer (an RZ in the last layer cannot change ⟨Z⟩ so it isn't added), both}. That's 9 configs, `scripts/phase3b_variants.py`. Simulator extended and verified against PennyLane (1,000 pairs per variant, < 1e-6; RZ gradients vs parameter-shift). Phase 3 weights reload bit-identically.
- **Procedure:** identical to Phase 3 (Adam, balanced BCE, lr ∈ {3e-3, 1e-2, 3e-2} on seed-0 dev, seeds 0–4, early stop on dev EER).
- **Rules:**
  - each variant is scored on eval once, and reported whatever the result;
  - the **overall quantum headline = lowest mean dev EER across all 25 trained quantum configs** (16 from Phase 3 + 9 from Phase 3b = 25), chosen before eval is loaded;
  - the paper states how many quantum configurations were tried (Phase 3: 16 trained + 1 frozen; Phase 3b: 9).
- **No further variants after this** unless the user asks again; each one would be another look at eval.

## 2026-12-07 — Phase 3b results (pre-declared variants; done)
- `results/phase3b/*.json` (sweep, commit `e381f7a`, clean), `results/phase3b_eval.json` (one-time eval).
- **Dev / eval EER, 5 seeds:**
  - Re-uploading: L2 0.52 / 2.75%, L3 0.71 / 3.05%, L4 0.53 / 2.77%.
  - RZ: L2 0.57 / 2.75%, L3 0.47 / 2.62%, **L4 0.455 / 2.60 ± 0.04% (217 params)**.
  - Both: L2 0.52 / 2.74%, L3 0.70 / 3.04%, L4 0.52 / 2.77%.
- **Overall dev-selected quantum (pre-declared rule, 25 trained configs): still L4_shared (dev 0.447%), eval 2.61 ± 0.04%, CI [2.44, 2.80]%, 193 params.** Re-uploading hurts slightly; RZ is neutral. The conclusion is unchanged: competitive with, slightly behind, matched classical heads (2.28–2.34%).
- The figure now includes the 9 variants in the quantum series (`figures/params_vs_eer.*`).
- **User's framing guidance (2026-12-07):** the paper will say the trained quantum head is *competitive*, not superior. The user also asked whether the quantum part reduces cost. Answer given: no. Classical heads are the same size or smaller (21–161 vs 193 params), the head is ~0.00007% of the ~300M-param frozen backbone, and inference needs 20 circuits per utterance (× shots on hardware) vs one 160-element dot product. The paper must not claim reduced size or compute.
- **Next step:** Phase 5 (shot noise: 128/512/1024/4096/analytic on the dev-selected head and a few others; optional shot-aware training). Then Phase 6, which needs the user's OK on subset size and runtime (PLAN §7).

## 2026-12-07 — Phase 5 pre-declaration (written and committed BEFORE any Phase 5 training or eval)
- **Shot model:** each 8-qubit tile circuit is measured S times on all wires (multinomial over the 256 basis-state probabilities, as hardware returns). ⟨Z_w⟩ is the mean of the ±1 outcomes. **Shot noise only, no device noise** (the optional device-noise model is not done). New code: `circuits.probs`, `circuits.shot_expvals`, `QuantumHead.shots` (straight-through gradient), and tests for unbiasedness, binomial variance and integer counts (41 pass).
- **Shot grid:** S ∈ {128, 512, 1024, 4096, analytic}, with 5 independent shot draws per model seed (analytic: 1).
  - EER per model seed = mean over draws. Reported as mean ± std over the 5 model seeds, plus the mean within-seed draw std.
  - ACC at the dev-EER threshold, computed on dev at the same S and draw.
- **Heads evaluated** (fixed list):
  - Phase 3 L4_shared (dev-selected, analytic training);
  - Phase 3 L2_shared (the original architecture with θ trained);
  - Phase 3 L2_shared_frozen (the untrained original circuit);
  - shot-aware L4_shared trained at S = 128 and S = 1024.
- **Shot-aware training:** same procedure as Phase 3 (Adam, balanced BCE, lr ∈ {3e-3, 1e-2, 3e-2} by seed-0 dev EER, seeds 0–4, early stopping on dev EER). The training forward pass and the dev early-stopping score are both sampled at the training S. Everything is reported whatever the result. No further shot configurations will be added after this.
- Script: `scripts/phase5_shots.py` (train / eval / plot). Outputs: `results/phase5/*.json`, `results/phase5_eval.json`, `figures/eer_vs_shots.*`.

## 2026-12-07 — Phase 5 results (shot noise; done)
- `results/phase5/L4_shared_train{128,1024}.json` (shot-aware sweeps, commit `b13eb73`). One-time eval: `results/phase5_eval.json` (run from clean `b13eb73`). Figure: `figures/eer_vs_shots.pdf/.png`, table view `figures/eer_vs_shots.csv`.
- **Eval EER (%), mean ± std over 5 model seeds; 5 shot draws per seed, shots 128 / 512 / 1024 / 4096 / analytic:**
  - L4_shared, analytic training (dev-selected, 193 params): 2.62 / 2.61 / 2.62 / 2.61 / 2.61 (std ~0.04). **No measurable degradation down to 128 shots.**
  - L4_shared, trained with 128 shots: 2.67 / 2.67 / 2.67 / 2.68 / 2.68 (± 0.18). Dev 0.495%.
  - L4_shared, trained with 1024 shots: 2.61 / 2.61 / 2.61 / 2.61 / 2.61 (± 0.06). Dev 0.460%.
  - L2_shared (original architecture, θ trained, 177): 3.01 / 2.96 / 2.96 / 2.97 / 2.97 (± 0.33).
  - L2_shared_frozen (untrained original circuit, 161): **3.59** / 3.24 / 3.20 / 3.15 / 3.14 (± 0.57–0.74). This is the only head that degrades clearly at 128 shots.
  - Shot-draw std within a seed: 0.01–0.06 pp. AUC 0.997 for every L4 head at every shot count. ACC stays ≈ 89–90% (the dev→eval threshold-shift issue from Phase 3; the dev threshold was recomputed at each shot count).
- **Reading:**
  - Trained heads are robust to shot noise. The linear read-out sums 160 ⟨Z⟩ estimates, so the per-estimate noise (std ≤ 1/√S ≈ 0.09 at 128 shots) mostly averages out.
  - Shot-aware training brings no benefit here, because there is nothing to recover. The 128-shot training is slightly worse but within seed noise.
  - The untrained circuit's dense read-out is the most shot-sensitive.
- **Running-cost implication for the paper:** on hardware each utterance needs 20 circuits × S shots (2,560 executions at 128 shots). That is feasible, but still far more than one 160-element dot product.
- **Caveat:** shot noise only. No gate or readout errors, decoherence or device noise model (the PLAN marks the device-noise model as optional; not done). The paper must label this as a shot-noise simulation.
- Tests: 41 pass.
- **Next step:** Phase 6 (acoustic robustness on the same subset, plus the honest QDC ablation). Per PLAN §7, confirm the subset size and runtime budget with the user before starting.

## 2026-12-07 — Phase 6 pre-declaration (written and committed BEFORE any Phase 6 extraction or eval)
- **User decision (PLAN §7):** subset of 10,000 eval utterances; runtime budget about 2 h is OK.
- **Subset:** `data/subsets/noise_subset.csv`, a stratified split by attack (sklearn `train_test_split`, seed 0): 1,032 bonafide and 689–690 per attack A07–A19. sha256 is in `results/phase6/subset.json`. Every condition uses this list.
- **Conditions (11):** clean (re-extracted; must match the saved eval embeddings, cosine > 0.999); AWGN at 0, 5, 10 and 20 dB; reverb (RT60 0.3 s, reverb only); 10 dB + Wiener; and the 10 dB QDC variants:
  - a. QDC as in the paper;
  - b. tilt only (gate = 0.5);
  - c. gate only (no tilt);
  - d. none (= AWGN 10 dB);
  - **a constant 0.45 mask** (no gate, no tilt). Added because QDC changes the waveform level and the backbone gets raw, unnormalised audio.
  - Ablation e (trained QDC) is not done.
- **Noise is seeded per utterance** (`default_rng([utt_number, snr])`), so all 10 dB variants share the identical noisy waveform. The original used unseeded global noise.
- **QDC:** exact port of `quantum_stft_denoiser.py` + `quantum_denoiser_v2.py` (copied verbatim to `docs/reference/`).
  - Verified against the original to < 1e-5 (with a PennyLane stand-in for its qiskit layer), and the circuit against PennyLane to < 1e-10.
  - Shots: **1,024**, as the paper states (the code's default was 128). CNOT order as in the **code**, `cx(0,1)` then `cx(1,0)`; the paper's description must be corrected.
  - Parameters are the original's zeros (never trained). **Finding (tested):** with zero parameters the circuit gives ⟨Z0⟩ = cos a·cos b and ⟨Z1⟩ = cos a, so the "quantum gate" is exactly sigmoid(0.45·cos a·(1 + cos b)), a closed-form classical function of two frame features (`tests/test_noise.py`).
- **Heads (6, all trained on clean train and tuned on clean dev; nothing adapted to noise):**
  - quantum L4_shared (dev-selected);
  - quantum L2_shared_frozen (untrained original circuit);
  - classical linear_tile;
  - classical dev-selected torch head (mlp6_scaled);
  - L1 logistic on the raw embedding (C=0.5) and on `_LiteVQC` features (C=1.0), refit on train for seeds 0–4.
  - Metrics: EER mean ± std over 5 seeds, plus an utterance-bootstrap 95% CI of the seed-mean EER; AUC; ACC at the clean-dev threshold.
- **Each cell is computed once and reported whatever the result.** Script: `scripts/phase6_robustness.py`; new module `src/hqcnn/noise.py`; backbone gains a `transform` hook. 46 tests pass.
- **Amendment (logged before any degraded condition was extracted):** the pre-declared clean cross-check (min cosine > 0.999 vs the saved eval embeddings) failed on the 10,000 files with a minimum of 0.9921. That aborted the run before anything was saved. Investigation on 600 subset files:
  - median 0.9999995 and 1st percentile 0.9996, with a few outliers down to about 0.995;
  - with cuDNN TF32 off the outliers are *different files* (the worst default-mode file gives 0.999997 with TF32 off), and batching makes no difference.
  - Conclusion: rounding sensitivity of a few utterances, not a pipeline mismatch. The saved embeddings came from another GPU.
  - New check: median > 0.99999, 1st percentile > 0.999, min > 0.99. Embeddings are now saved before the check.
  - All Phase 6 conditions are extracted through the same pipeline (default settings, as in the Phase 2 dev extraction), so within-Phase-6 comparisons are unaffected.
- Runtime note: LA is on the HDD (37 ms per uncached flac read). The first pass is I/O-bound at about 550 utterances/min; later passes hit the OS file cache.

## 2026-12-07 — Phase 6 results (acoustic robustness + QDC ablation; done)
- **Extraction:** all 11 conditions finished, about 1 h 35 min in total. Embeddings are in `data/embeddings/phase6/<cond>.npy`, with seconds and sha256 per condition in `results/phase6/extract_<cond>.json`. The clean check passed under the amended rule: min 0.9921, 1st percentile 0.99947, median 0.9999996.
- **Eval:** run once, at commit `801e67a` (clean tree), via `python scripts/phase6_robustness.py eval`. All numbers below come from `results/phase6_robustness.json`, which also holds the per-seed values, bootstrap CIs, AUC and ACC. The log is in `results/raw/phase6_eval.log`.
- **Eval EER (%) on the 10,000-utterance subset, mean ± std over seeds 0–4.** Clean values differ slightly from the full-eval numbers of Phases 3–4 because this is a subset, so compare only within this table.

| condition | quantum L4_shared (dev-sel.) | quantum L2 frozen (original) | linear_tile | mlp6_scaled | L1 raw (C=0.5) | L1 _LiteVQC (C=1.0) |
|---|---|---|---|---|---|---|
| clean | 2.40 ± 0.05 | 2.95 ± 0.56 | 2.28 ± 0.08 | 2.87 ± 0.23 | 2.24 ± 0.00 | 1.94 ± 0.00 |
| AWGN 0 dB | 32.92 ± 0.41 | 32.46 ± 0.36 | 33.28 ± 0.08 | 32.28 ± 0.77 | 34.01 ± 0.00 | 34.42 ± 0.00 |
| AWGN 5 dB | 27.29 ± 0.81 | 27.31 ± 0.51 | 27.41 ± 0.12 | 27.44 ± 0.40 | 28.39 ± 0.00 | 27.91 ± 0.00 |
| AWGN 10 dB | 20.13 ± 0.95 | 21.15 ± 1.01 | 19.61 ± 0.06 | 21.34 ± 1.11 | 21.12 ± 0.00 | 19.96 ± 0.00 |
| AWGN 20 dB | 11.05 ± 0.45 | 11.74 ± 0.95 | 10.43 ± 0.21 | 12.89 ± 0.62 | 11.06 ± 0.00 | 10.38 ± 0.00 |
| reverb | 27.14 ± 2.74 | 26.86 ± 4.78 | 28.96 ± 0.86 | 17.17 ± 5.55 | 26.67 ± 0.04 | 35.67 ± 0.00 |
| 10 dB + Wiener | 14.42 ± 1.06 | 14.61 ± 1.12 | 17.46 ± 0.69 | 13.05 ± 1.81 | 16.91 ± 0.05 | 19.09 ± 0.00 |
| 10 dB + QDC (paper) | 20.79 ± 0.60 | 21.36 ± 0.41 | 21.39 ± 0.22 | 22.00 ± 0.19 | 21.49 ± 0.00 | 19.86 ± 0.00 |
| 10 dB + QDC tilt only | 19.02 ± 0.53 | 19.67 ± 0.56 | 19.58 ± 0.15 | 20.41 ± 0.56 | 19.67 ± 0.00 | 18.36 ± 0.03 |
| 10 dB + QDC gate only | 22.70 ± 0.75 | 22.67 ± 0.64 | 22.34 ± 0.16 | 23.46 ± 0.35 | 23.15 ± 0.00 | 22.09 ± 0.00 |
| 10 dB + constant 0.45 mask | 21.46 ± 1.00 | 21.67 ± 0.71 | 21.20 ± 0.19 | 22.80 ± 0.53 | 21.80 ± 0.00 | 21.14 ± 0.00 |

- **Findings:**
  1. **Every head degrades in about the same way.** At AWGN 10 dB the six heads lie between 19.6 and 21.3%, and their bootstrap 95% CIs overlap. There is no robustness advantage for the quantum heads, trained or untrained.
  2. **QDC as in the paper does not help.** It is 0.2–1.8 points *worse* than no denoising for five of six heads and 0.1 better for _LiteVQC (19.86 vs 19.96), well inside the CI.
     - Its quantum gate on its own is the worst variant for every head.
     - A constant 0.45 mask (pure gain change, no circuit) is within 1.3 points of full QDC, and tilt-only (purely classical) is the best QDC variant for every head. Whatever QDC does comes from its classical tilt, not from the circuit.
  3. **The classical Wiener filter is the effective denoiser:** it lowers EER by 2–8 points for the trained heads, but only by 0.9 for _LiteVQC.
  4. **Reverb gives a large seed spread** (mlp6 17.2 ± 5.6, L2 frozen 26.9 ± 4.8), so no ranking between heads is reliable there.
- **Notes:**
  - The L1 heads are refit deterministically, so their 5 seeds give identical or near-identical fits and their std is ≈ 0. That is not a measure of training variance.
  - ACC is uninformative here: it uses the clean-dev threshold, and the subset is 90% spoof. Reverb gives about 92% ACC at about 27% EER; AWGN drops ACC to about 52%. EER is the primary metric.
- **Next:** Phase 7, freeze results (`RESULTS.md`, `run_all`). Before Phase 8, agree the claims with the user (PLAN §7).

## 2026-12-08 — Phase 7: results frozen and reproduced (done)
- **New:** `docs/RESULTS.md` (every final table, rendered only from `results/*.json` by `scripts/freeze.py report`, each table linking its source JSON), `results/inputs_manifest.json` (sha256 of the 134 frozen input files: embeddings, Phase 6 subset, checkpoint), `scripts/run_all.ps1`, `README.md`.
- `HQCNN_OUT` (in `src/hqcnn/results.py`) sends a rerun's results and figures to a separate folder, so the frozen `results/` and `figures/` are never overwritten. The figure scripts now write through it.
- **Not rerun:** embedding extraction (Phase 2 dev, Phase 6 conditions). Those outputs are frozen inputs, checked by sha256 before every rerun.
- **Fresh rerun** (`scripts/run_all.ps1`, commit `08f476c`, clean tree): 2026-12-07 20:24 to 2026-12-08 00:28, about 4 h on the RTX 3060.
  - Frozen inputs verified; 46 tests pass; both Phase 2 audio checks pass.
  - **All 46 result JSONs are identical to the frozen ones** in every field except timings (training seconds, extraction speed). Training is bit-for-bit deterministic on this machine.
  - `docs/RESULTS.md`, `figures/params_vs_eer.csv` and `figures/eer_vs_shots.csv` are **byte-identical**. Log: `results/raw/run_all.log`; rerun outputs in `rerun/` (git-ignored).
  - Phase 7's "done when" is met.
- **Note:** the early small configs ran up to 1.9× slower than the first time. The CPU-bound kernel launches were slowed by background desktop load; the GPU was not throttled (driver reason: idle only).
- **Repository decisions (user, 2026-12-07):**
  - Publish to the original GitHub repo as a new branch, keeping the old code and its tag untouched.
  - Strip the co-author trailers from history first, with an old→new commit map, because `results/*.json` record the old hashes.
  - Push only after the Phase 8 claims are agreed.
- **Next:** history rewrite + commit map (local only). Then the PLAN §7 decision point before Phase 8: agree the final claims with the user and supervisors.
- **History rewrite done (2026-12-08):**
  - The co-author trailers were removed from all 29 affected commits (`git filter-branch --msg-filter`). On the user's request, the tool instruction file and the tool mentions in `docs/PLAN.md`, `docs/PROGRESS.md` and `docs/reference/analysis.py` (one path) were also removed from every commit. No code or result file changed.
  - Every commit hash changed. `docs/commit_map.csv` maps each original commit (as recorded in the results) to its current one; it covers all 12 commits recorded in `results/*.json` (`git_commit` there is the **old** hash).
  - The pre-rewrite backups were deleted on the user's instruction.
  - Remote `origin` added (the original GitHub repo). **Nothing pushed.**

## 2026-12-08 — Phase 8: paper rewrite for the Array submission (drafted)
- **Claims agreed (PLAN §7):** the user confirmed that the supervisors agree. The paper shows how a trainable quantum circuit can be built into a classical anti-spoofing system as its head, with accuracy comparable to classical heads: not better, smaller or more robust. Title unchanged. Hardware section dropped (replaced by the shot study). The cover letter discloses the recomputation.
- **Status from the emails:**
  - Measurement rejected R1 on 2026-09-21 and offered conditional acceptance at Array.
  - The transfer arrived at Array as ARRAY-D-26-08959, in "Submissions Sent Back to Author" (2026-12-07). Not published.
  - Reviewers: R1 said references [16, 21–24] were wrong; R2 said there were AI mistakes; R3 recommended acceptance.
- **New folder `paper/array_submission/`** (outside the repo; the old v1 folder and `additional docs/` are untouched):
  - `Journal.tex`: a complete rewrite in `elsarticle`. Exact method description; Tables 1–4 copied from `docs/RESULTS.md`; Figures 1–3 redrawn in TikZ/quantikz; Figures 4–5 are the frozen figures. Anonymised: no CRediT initials, and the repository link moved to the cover letter.
  - `references.bib`: all 26 entries checked against Crossref, each with a DOI. Corrections: F2Mamba vol 181→205 (2027) with all authors; Gong 2024 full authors; CLAD is now the published version, KBS 335 (2026); Tak 2022 is Odyssey 2022; missing volumes added.
  - `Cover_Letter.pdf/.tex`, `Response_to_Reviewers.pdf/.tex`, `Highlights.docx` (5 bullets ≤ 85 chars), copies of the title page, CRediT and acknowledgements, and `SUBMISSION_CHECKLIST.md` (EM item types and remaining steps).
- **Check:** all 175 mean ± std values in `Journal.tex` match `docs/RESULTS.md` (script check).
- **Issues:**
  - The local MiKTeX is out of support: its package server is unreachable and `elsarticle`, `booktabs` and `quantikz` are missing. Fetching packages from CTAN and running `latexdiff` were blocked by the permission system. So `Journal.tex` has **not been compiled**, and the marked-up PDF does not exist yet. The letters compile locally with base LaTeX.
  - The Array Guide for Authors could not be fetched (ScienceDirect blocks automated access), so the review model and the abstract/keyword limits are unconfirmed.
- **Next:**
  - Compile on Overleaf and check Figures 1–3.
  - Make `Journal_diff.pdf` with latexdiff against `v1/Journal.tex`.
  - Authors confirm the open items in the checklist (affiliation, funding, approval of the letter).
  - Push the `corrected` branch to GitHub before submitting, since the cover letter links to it.
- **Update (same day):** at the user's request the cover letter and response are now `.docx` files (the `.tex`/`.pdf` versions were removed) and are worded as further study after the Measurement decision. They keep one factual sentence saying that part of the earlier evaluation code used a classical approximation, and that the earlier hardware run did not execute on the device. The hardware section is framed as future work. Manuscript §4.4 is shortened to match.

## 2026-12-09 — Phase 8 continued
- The user compiled the manuscript on Overleaf and sent screenshots. Figures 1–3 render. Fixes: in Figure 2 the header labels overlapped and the first CNOT ring touched the gate boxes; in Figure 1 two box widths were too small.
- `paper/array_submission/Journal_diff.tex` made with latexdiff-so (CTAN) against `v1/Journal.tex`, at the user's request. TikZ/quantikz are treated as pictures, and the old figures are commented out. Not compiled locally: compile it on Overleaf.
- Title page: Puspita Barua's affiliation set to BRAC University (user).
- **Next:** compile `Journal_diff.tex` on Overleaf; create the Declarations file with Elsevier's tool; push the `corrected` branch; submit.

## 2026-12-13 — Phase 8: response to reviewers reformatted
- `paper/array_submission/Response_to_Reviewers.docx` rebuilt in the authors' house format (taken from `paper/additional docs/Response to Reviewers.docx`): header table, "Dear Concern," opening, editor quote, reviewer comments numbered in black bold, replies in red italic with ">>".
- Reviewer comments quoted verbatim from the Measurement decision email (MEAS-D-26-13644R1). Content unchanged from the earlier draft apart from layout; the Authors row says "withheld for double-blind review".
- Next: upload to Array (EM) with the other files; GitHub push still awaiting approval.
- 2026-12-20: `Journal_diff.tex` failed on Overleaf: latexdiff had merged the new Table 4 caption with the deleted hardware section (a \caption spanning a \subsection and two tables). Rebuilt that block by hand-scripted repair (old text as deleted, new Table 4 as one added float); line endings normalised to LF. All 9 floats and captions checked; recompile on Overleaf to confirm.
