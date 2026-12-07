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
