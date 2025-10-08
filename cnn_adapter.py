# cnn_adapter.py
# Middle encoder adapter for Codecfake W2V-AASIST -> utterance embedding.
# Uses the repo's exact conventions:
# - 16 kHz audio
# - pad/truncate to 64_600 samples (~4.04 s)  [generate_score.py pad] 
# - Wav2Vec2 XLS-R-300M, take hidden_states[5]  [preprocess/generate_score]
# - reshape to (B, 1, hidden, time) then run W2V-AASIST; take 'feat' as embedding.

import os
import json
from typing import Optional
from quantum_stft_denoiser import QuantumSTFTDenoiser

import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor, Wav2Vec2Config
from transformers import Wav2Vec2Model, Wav2Vec2Config, Wav2Vec2FeatureExtractor



from torch.serialization import add_safe_globals
from torch.nn.parallel.data_parallel import DataParallel

# Denoiser toggle:
# - default ON
# - turn OFF by setting QDENOISER to one of: 0/off/false/no
# - legacy: Q_PRE_DENOISE=1 also turns it on
_qden_off = os.environ.get("QDENOISER", "on").lower() in ("0", "off", "false", "no")
USE_Q_PRE = (not _qden_off) or (os.environ.get("Q_PRE_DENOISE", "0") == "1")


_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CUT_SAMPLES = 64600  # matches repo convention

# --- deterministic-ish switches (torch cudnn) ---
def _set_seeds(seed: int = 688):
    import random
    import numpy as np
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def _pad_trunc_64600(wav_1d: torch.Tensor) -> torch.Tensor:
    """wav_1d: (T,) float32 in [-1,1], returns length==64600 (CPU tensor)."""
    wav = wav_1d.view(-1)
    L = wav.shape[0]
    if L >= _CUT_SAMPLES:
        return wav[:_CUT_SAMPLES].contiguous()
    # Repeat-pad to target length (same as repo)
    reps = int(_CUT_SAMPLES / L) + 1
    padded = wav.repeat(reps)[:_CUT_SAMPLES]
    return padded.contiguous()

def _resample_if_needed(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wav
    wav2 = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav2

def load_cnn(ckpt_path: str, cfg_path: Optional[str] = None):
    """
    Build the Codecfake W2V-AASIST model, load weights, push to _DEVICE, set .eval(), and return:
      {
        "model": the full W2V-AASIST torch module,
        "ssl":   frozen Wav2Vec2 XLS-R-300M backbone with output_hidden_states=True,
        "proc":  Wav2Vec2FeatureExtractor
      }
    Notes:
      - ckpt is expected to be torch.save(model) from training (as in repo).
      - cfg_path is unused here (kept for parity with your contract).
    """
    _set_seeds(688)

    # Load trained W2V-AASIST


    # allowlist DataParallel for safe unpickling (PyTorch >=2.6)
    add_safe_globals([DataParallel])

    try:
        obj = torch.load(ckpt_path, map_location=_DEVICE, weights_only=False)
    except TypeError:
        # older torch that doesn't accept the kwarg
        obj = torch.load(ckpt_path, map_location=_DEVICE)

    # unwrap DataParallel if needed
    model = obj.module if hasattr(obj, "module") else obj

    # If it's a state_dict, fail fast with a clear message (or rebuild the model here)
    if isinstance(model, dict):
        raise RuntimeError(
            "Checkpoint looks like a state_dict, not a full model. "
            "Load the correct *.pt that was saved with torch.save(model), "
            "or instantiate the W2V-AASIST arch and load the state_dict."
        )



    model.eval()
    model.to(_DEVICE)

    # Build frozen XLS-R front-end (paths can be HF hub ids)
    # Paper & code use facebook/wav2vec2-xls-r-300m and take hidden_states[5]
    # We'll rely on HF cache or local mirror.
    model_id = os.environ.get("XLSR_LOCAL_DIR", "facebook/wav2vec2-xls-r-300m")
    ssl_cfg = Wav2Vec2Config.from_pretrained(model_id)
    ssl = Wav2Vec2Model.from_pretrained(model_id, config=ssl_cfg).to(_DEVICE)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    ssl.config.output_hidden_states = True
    ssl.eval()
    for p in ssl.parameters():
        p.requires_grad = False


        # --- optional quantum pre-denoiser ---
    qpre = None
    if USE_Q_PRE:
        shots    = int(os.environ.get("Q_SHOTS", "128"))
        layers   = int(os.environ.get("Q_LAYERS", "2"))
        strength = float(os.environ.get("Q_STRENGTH", "0.9"))
        qpre = QuantumSTFTDenoiser(shots=shots, layers=layers, strength=strength).to(_DEVICE)

    return {"model": model, "ssl": ssl, "proc": proc, "qpre": qpre}




@torch.inference_mode()
def embed_waveform(bundle, wav: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    """
    Input:
      wav: 1D numpy array in [-1, 1]
      sr : sample rate of wav
    Output:
      emb: 1D numpy array (utterance embedding); dtype float32

    Steps:
      - resample to target_sr if needed
      - pad/truncate to 64_600 samples (repo convention)
      - optional quantum pre-denoise (qpre)
      - SSL forward (XLS-R), use hidden_states[5]
      - reshape to (B=1, C=1, hidden, time), run W2V-AASIST
      - take 'feat' from forward(...), return 1D vector
    """
    model = bundle["model"]
    ssl   = bundle["ssl"]
    proc  = bundle["proc"]
    qpre  = bundle.get("qpre", None)  # None when denoiser is OFF

    # to torch (mono)
    t = torch.from_numpy(wav.astype(np.float32))
    if t.ndim > 1:
        # average channels if stereo or shaped oddly
        t = t.mean(dim=-1)
    else:
        t = t.view(-1)

    # resample -> pad/trunc (to 64_600)
    t = _resample_if_needed(t.unsqueeze(0), sr, target_sr).squeeze(0).cpu()
    t = _pad_trunc_64600(t)

    # optional quantum pre-denoise
    if qpre is not None:
        # Support either a numpy-API denoiser or a torch-API module.
        try:
            t = torch.from_numpy(qpre(t.numpy(), sr=target_sr)).float()
        except Exception:
            t = qpre(t.to(_DEVICE)).detach().cpu()

    # XLS-R feature extraction (hidden layer 5)
    inputs = proc(t.numpy(), sampling_rate=target_sr, return_tensors="pt")
    h = ssl(inputs.input_values.to(_DEVICE), output_hidden_states=True).hidden_states[5]  # (1, T', D)
    w2v_feat = h.transpose(1, 2).unsqueeze(1).to(_DEVICE)  # (1, 1, D, T')

    # W2V-AASIST forward -> utterance embedding
    feat_vec, _ = model(w2v_feat)  # feat_vec: (1, EMB)
    emb = feat_vec.squeeze(0).detach().float().cpu().numpy()
    return emb
