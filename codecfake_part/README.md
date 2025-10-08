# Hybrid Quantum-Classical Neural Network for Audio Classification of Deepfake Detection

Wav2Vec2 + AASIST backbone with a parameter-efficient Quantum Denoising Circuit (QDC) and VQC head.

## Quickstart (Windows)
```powershell
python -m venv .venv
. .venv\Scripts\Activate
pip install --upgrade pip
pip install -r requirements.txt


Set environment (example paths):

```powershell
set XLSR_LOCAL_DIR=E:\T2430422\hf_models\wav2vec2-xls-r-300m_manual
set TRANSFORMERS_OFFLINE=1
```

## Typical Commands

* Build features: `python build_features_v5.py --out features\w2v2aasist_xlsr_qpre_v5`
* Predict one file: `python predict_one_pqc.py --wav path\to\file.flac --cnn-ckpt checkpoints\anti-spoofing_feat_model.pt --inferpack features\...\vqc_compact_inferpack.joblib`
* Score a manifest: `python score_manifest.py --manifest manifests\spoofceleb_dev_balanced.csv --out artifacts\dev_scores_vqc.csv --cnn-ckpt checkpoints\anti-spoofing_feat_model.pt --inferpack features\...\vqc_compact_inferpack.joblib`
* Evaluate: `python evaluate_scores.py --scores artifacts\dev_scores_vqc.csv --manifest manifests\spoofceleb_dev_balanced.csv --label-col label_text --out artifacts\dev_metrics_vqc.json`

## Repo Structure (key files)

* `cnn_adapter.py` — loads W2V2 + AASIST and makes embeddings
* `q_eval_pqc_v3.py` — quantum head (PennyLane)
* `predict_one_pqc.py`, `score_manifest.py`, `evaluate_scores.py` — inference / batch scoring / metrics
* `build_features_v5.py` — feature generation
* `plot_*.py` — ablation and comparison plots

## Ethical Use

For anti-spoofing research only. Do not use to create or distribute deceptive synthetic media.


MIT License

Copyright (c) 2025 Y. B. Arzoo & Puspita Barua

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
