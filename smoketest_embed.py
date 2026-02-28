import os, sys, numpy as np

# Point to your local XLS-R folder and force offline
os.environ.setdefault("XLSR_LOCAL_DIR", r"E:\T2430422\hf_models\wav2vec2-xls-r-300m_manual")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Make sure we can import cnn_adapter from your repo
repo_root = r"E:\T2430422\Main Code"
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from cnn_adapter import load_cnn, embed_waveform

# TODO: adjust this path if your checkpoint lives elsewhere
ckpt = r"E:\T2430422\Main Code\checkpoints\vocoder_w2v2aasist\anti-spoofing_feat_model.pt"

try:
    bundle = load_cnn(ckpt)
except Exception as e:
    print("load_cnn failed:", e)
    raise

# 1s of silence @16k just to probe end-to-end
wav = np.zeros(16000, dtype=np.float32)
emb = embed_waveform(bundle, wav, sr=16000)
print("OK, emb shape:", emb.shape, "dtype:", emb.dtype)
