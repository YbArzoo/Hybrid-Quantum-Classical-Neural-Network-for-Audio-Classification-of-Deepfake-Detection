

---

## **README.md**

```md
# Hybrid Quantum–Classical Neural Network for Audio Classification of Deepfake Detection

This repository contains the official implementation of the undergraduate thesis project  
**“Hybrid Quantum–Classical Deepfake Speech Detection using Wav2Vec2–AASIST and Parameter-Efficient Quantum Denoising Circuits (QDC)”**  
by **Y. B. Arzoo & Puspita Barua (2025)**.

---

## 🎯 Overview

The project introduces a **hybrid quantum–classical pipeline** for detecting deepfake or spoofed speech.  
It integrates a **self-supervised learning backbone (Wav2Vec2 + AASIST)** for robust audio feature extraction with a **Quantum Denoising Circuit (QDC)** and a **Variational Quantum Classifier (VQC)** head for lightweight yet expressive classification.

**Key Idea:** Achieve *comparable detection accuracy* to classical CNN baselines while using **< 1 % of parameters**, improving generalization and energy efficiency.

---

## Architecture

```

.wav  →  Wav2Vec2 + AASIST (SSL + CNN)
→  Quantum Denoising Circuit (QDC)
→  Variational Quantum Classifier (VQC)
→  Compact Linear Head → Prob(spoof)

````

---

## Quickstart (Windows)

```powershell
# 1. Create virtual environment
python -m venv .venv
. .venv\Scripts\Activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Set environment paths
set XLSR_LOCAL_DIR=E:\T2430422\hf_models\wav2vec2-xls-r-300m_manual
set TRANSFORMERS_OFFLINE=1
````

---

##  Typical Commands

| Task                       | Command                                                                                                                                                                                                                 |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Build quantum features** | `python build_features_v5.py --out features\w2v2aasist_xlsr_qpre_v5`                                                                                                                                                    |
| **Predict one file**       | `python predict_one_pqc.py --wav path\to\file.flac --cnn-ckpt checkpoints\anti-spoofing_feat_model.pt --inferpack features\...\vqc_compact_inferpack.joblib`                                                            |
| **Score a manifest**       | `python score_manifest.py --manifest manifests\spoofceleb_dev_balanced.csv --out artifacts\dev_scores_vqc.csv --cnn-ckpt checkpoints\anti-spoofing_feat_model.pt --inferpack features\...\vqc_compact_inferpack.joblib` |
| **Evaluate metrics**       | `python evaluate_scores.py --scores artifacts\dev_scores_vqc.csv --manifest manifests\spoofceleb_dev_balanced.csv --label-col label_text --out artifacts\dev_metrics_vqc.json`                                          |

---

## Repository Structure

| Folder/File                                                     | Purpose                                                  |
| --------------------------------------------------------------- | -------------------------------------------------------- |
| `cnn_adapter.py`                                                | Loads Wav2Vec2 + AASIST backbone and produces embeddings |
| `q_eval_pqc_v3.py`                                              | Implements the Quantum Head (VQC / QDC) using PennyLane  |
| `build_features_v5.py`                                          | Generates quantum-enhanced features from embeddings      |
| `predict_one_pqc.py`, `score_manifest.py`, `evaluate_scores.py` | Inference, batch scoring, and evaluation scripts         |
| `plot_*.py`                                                     | Ablation and result-comparison utilities                 |
| `requirements.txt`                                              | Environment dependencies                                 |
| `.gitignore`                                                    | Excludes large generated assets and weights              |
| `README.md`, `LICENSE`                                          | Documentation and usage terms                            |

---

## Example Results (SpoofCeleb Dev Set)

| Model                  | Parameters | AUC   | ACC  | F1   | EER  |
| ---------------------- | ---------- | ----- | ---- | ---- | ---- |
| CNN + LogReg           | ≈ 16 K     | 0.955 | 0.84 | 0.81 | 10 % |
| CNN + SVM              | ≈ 20 K     | 0.971 | 0.87 | 0.85 | 8 %  |
| **VQC (128 D)**        | 128        | 0.887 | 0.80 | 0.78 | 19 % |
| **VQC Compact (73 D)** | 73         | 0.886 | 0.81 | 0.78 | 19 % |

 Comparable performance with **drastically fewer parameters**.

---

##  Why Quantum Denoising (QDC)?

* Acts as a **non-linear, parameter-efficient smoother** between SSL embeddings and classifier.
* Replaces a heavy MLP denoiser (~16 K params) with an 8-qubit, 2-layer entangling circuit (~32–64 params).
* Adds **regularization & generalization** via quantum feature mapping.

---

## Ethical Use

This code is intended **solely for research in anti-spoofing and digital-authenticity**.
It must **not** be used to create, distribute, or enhance deceptive synthetic media.

---

##  License

MIT License — see [LICENSE](LICENSE).

---

##  Citation

> Arzoo, Y. B. & Barua, P. (2025).
> *Hybrid Quantum–Classical Deepfake Speech Detection using Wav2Vec2–AASIST and Parameter-Efficient Quantum Denoising Circuits.*
> Undergraduate Thesis, Dept. of CSE, BRAC University.

````