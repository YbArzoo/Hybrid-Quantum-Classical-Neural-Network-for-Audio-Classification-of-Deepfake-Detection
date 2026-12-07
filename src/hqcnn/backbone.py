"""Frozen XLS-R + W2V-AASIST embedding extraction, matching the original extract_eval_embeddings.py.

Per file: read 16 kHz mono, cut 4 s windows every 2 s (last window aligned to the end; files <= 4 s give
one window), zero-pad each window to 64,000 samples, raw waveform (no normalisation) -> XLS-R 300M
last_hidden_state -> W2V-AASIST 'last_hidden' (160-D) -> mean over windows.
Only change: windows from several files are batched together (BatchNorm/dropout are in eval mode, so
outputs are per-window and batching doesn't change them beyond float rounding).
"""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model

from hqcnn.w2vaasist import W2VAASIST

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "checkpoints" / "best_w2v_model.pth"
XLSR_ID = "facebook/wav2vec2-xls-r-300m"
SR, SEG_SEC, HOP_SEC = 16000, 4.0, 2.0
SEG = int(SEG_SEC * SR)


def load_backbone(device="cuda", ckpt=CKPT, xlsr=XLSR_ID):
    """Return (ssl, aasist), both frozen and in eval mode. Raises if CUDA or a weight is missing."""
    ssl = Wav2Vec2Model.from_pretrained(xlsr).to(device).eval()
    aasist = W2VAASIST().to(device)
    aasist.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
    aasist.eval()
    for p in list(ssl.parameters()) + list(aasist.parameters()):
        p.requires_grad = False
    return ssl, aasist


def frame_samples(n, sr, seg_sec, hop_sec):
    """Window spans, verbatim from the original."""
    seg = int(round(seg_sec * sr))
    hop = int(round(hop_sec * sr))
    if n <= seg:
        return [(0, n)]
    starts = list(range(0, n - seg + 1, hop))
    if starts[-1] != n - seg:
        starts.append(n - seg)
    return [(s, s + seg) for s in starts]


def windows(path, transform=None):
    """(n_windows, 64000) float32 array for one file. transform(wav, path) -> wav of the same length is applied
    to the whole waveform before windowing (Phase 6 degradations / denoisers), as in the original scripts."""
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype("float32")
    if sr != SR:
        raise ValueError(f"{path}: sample rate {sr}, expected {SR} (the original never resampled)")
    if transform is not None:
        n, wav = len(wav), transform(wav, path)
        assert len(wav) == n and wav.dtype == np.float32, f"{path}: transform changed length or dtype"
    out = []
    for a, b in frame_samples(len(wav), sr, SEG_SEC, HOP_SEC):
        seg = wav[a:b]
        out.append(np.pad(seg, (0, SEG - len(seg))) if len(seg) < SEG else seg[:SEG])
    return np.stack(out)


@torch.no_grad()
def embed_files(paths, ssl, aasist, device="cuda", max_windows=16, transform=None):
    """List of audio paths -> (N, 160) float32 embeddings. Any unreadable file raises."""
    wins = [windows(p, transform) for p in paths]
    owner = np.repeat(np.arange(len(paths)), [len(w) for w in wins])
    allw = np.concatenate(wins)
    feats = np.empty((len(allw), 160), np.float32)
    for i in range(0, len(allw), max_windows):
        x = torch.from_numpy(allw[i:i + max_windows]).to(device)
        h = ssl(x).last_hidden_state.transpose(1, 2).unsqueeze(1)  # (B, 1, 1024, frames)
        feats[i:i + max_windows] = aasist(h)[0].float().cpu().numpy()
    out = np.zeros((len(paths), 160), np.float32)
    np.add.at(out, owner, feats)
    return out / np.bincount(owner, minlength=len(paths))[:, None].astype(np.float32)
