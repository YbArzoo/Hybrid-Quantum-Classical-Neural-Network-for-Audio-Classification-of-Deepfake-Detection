# Model Card — VQC Compact Head (v5)

**Task:** Spoof detection (binary: bonafide=0, spoof=1)  
**Dataset:** SpoofCeleb (balanced dev for reporting)  
**Pipeline:** 16 kHz mono → 4s/2s segments → Quantum STFT denoiser → XLS-R 300M → W2V-AASIST → mean-pool → QuantumHeadV3 (VQC/SEL, tiles=16, layers=2, angle_scale=1.0, shots=0) → 128-D → L1-pruned LR (k=18 kept) → **19 params**

**Outputs:**  
- `prob_spoof ∈ [0,1]`  
- Thresholds: 0.5 (default) and `thr_eer ≈ 0.66` (saved in inferpack)

**Dev Metrics (balanced):**
- AUC ≈ **0.935**, ACC ≈ **0.875**, F1 ≈ **0.882**, EER ≈ **0.128**

**Files:**  
- Inferpack: `features/.../vqc_compact_inferpack.joblib`  
- Baselines: `features/.../classical_baselines.joblib`  
- Scores: `artifacts/dev_scores_vqc.csv`  
- Plots: ROC/CM/Calib, `auc_vs_params_v5.png`

**Notes:** Frontend (SSL+CNN) is **frozen**; parameters quoted are **head-only**. Shots=0 (analytic) for stability.
