# RUNBOOK — v5 (SpoofCeleb)

## Env
- Python: 3.12
- Create venv + install: `pip install -r requirements.txt`
- HF offline:
  - XLSR_LOCAL_DIR = E:\T2430422\hf_models\wav2vec2-xls-r-300m_manual
  - TRANSFORMERS_OFFLINE = 1

## Build features (already done for v5 arrays)
python build_features_v5.py `
  --out "E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v5" `
  --tiles 16 --layers 2 --shots 0 --angle-scale 1.0

## Train compact VQC head (shots=0)
# (This produced vqc_compact_inferpack.joblib)
<commands you ran / snippet you saved>

## Score + evaluate (dev)
python main.py score_dev
python main.py eval_dev

## Baselines (arrays)
python train_baselines.py
python evaluate_baselines.py `
  --featdir "E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v5" `
  --out     "E:\T2430422\Main Code\artifacts\dev_metrics_baselines_v5.json"

## Plots
- ROC/CM/Calib: via `main.py eval_dev`
- Params vs AUC (95% CI):
python plot_params_vs_auc_v5.py `
  --scores_vqc_csv "E:\T2430422\Main Code\artifacts\dev_scores_vqc.csv" `
  --manifest       "E:\T2430422\Main Code\manifests\spoofceleb_dev_balanced.csv" `
  --featdir        "E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v5" `
  --inferpack      "E:\T2430422\Main Code\features\w2v2aasist_xlsr_qpre_v5\vqc_compact_inferpack.joblib" `
  --out            "E:\T2430422\Main Code\artifacts\auc_vs_params_v5.png"

## Artifacts to include
- artifacts\dev_scores_vqc.csv
- artifacts\dev_metrics_vqc.json
- artifacts\roc_vqc_shots0_v5.png
- artifacts\cm_thresh_0.50_vqc_shots0_v5.png
- artifacts\cm_thresh_EER_vqc_shots0_v5.png
- artifacts\reliability_vqc_shots0_v5.png
- artifacts\auc_vs_params_v5.png
- artifacts\per_attack_auc_bars_v5.png (if multi-attack)
- features\...\vqc_compact_inferpack.joblib
- features\...\classical_baselines.joblib
