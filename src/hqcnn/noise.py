"""Acoustic degradations and denoisers for Phase 6, ported from the original repo.

add_awgn / add_reverb: noise_transforms.py, but with an explicit numpy Generator (the original used the global,
unseeded np.random, so its noisy sets cannot be regenerated). wiener: extract_wiener_embeddings.py (scipy default).
QDC: quantum_stft_denoiser.py + quantum_denoiser_v2.py (docs/reference/), vectorised over frames, exact 2-qubit
statevector with optional multinomial shots. Verified against the original in tests/test_noise.py.
"""
import math

import numpy as np
import torch
from scipy import signal


def add_awgn(wav, snr_db, rng):
    sig_power = np.mean(wav ** 2)
    if sig_power == 0:
        return wav  # silent input: unchanged, as in the original
    noise = rng.normal(0, np.sqrt(sig_power / 10.0 ** (snr_db / 10.0)), len(wav))
    return (wav + noise).astype(np.float32)


def add_reverb(wav, rng, sr=16000, rt60=0.3):
    t = np.arange(0, int(sr * rt60)) / sr
    ir = rng.normal(0, 1, len(t)) * np.exp(-t * (6.0 * np.log(10.0) / rt60))
    rev = signal.fftconvolve(wav, ir, mode="full")[:len(wav)]
    if np.max(np.abs(rev)) > 0:
        rev = rev * (np.max(np.abs(wav)) / np.max(np.abs(rev)))  # back to the original peak level
    return rev.astype(np.float32)


def wiener(wav):
    return signal.wiener(wav).astype(np.float32)


def _ry(st, ang, q):
    """RY on qubit q of a (T, 2, 2) state indexed [q0, q1]; ang (T,)."""
    c, s = torch.cos(ang / 2)[:, None], torch.sin(ang / 2)[:, None]
    a, b = st.select(q + 1, 0), st.select(q + 1, 1)
    return torch.stack([c * a - s * b, s * a + c * b], dim=q + 1)


def qdc_circuit(a0, a1, params, shots=None, generator=None):
    """The original 2-qubit circuit per frame: RY(x0), RY(x1); per layer k: RY(theta_k) on both, CNOT(0,1),
    RY(phi_k) on both, CNOT(1,0). params = [theta (2*layers), phi (2*layers)]. Returns (<Z0>, <Z1>), (T,) each,
    analytic or from `shots` joint measurements."""
    T = len(a0)
    params = torch.as_tensor(np.asarray(params, dtype=np.float64), device=a0.device)
    n = len(params) // 2
    st = torch.zeros(T, 2, 2, dtype=torch.float64, device=a0.device)
    st[:, 0, 0] = 1
    st = _ry(_ry(st, a0.double(), 0), a1.double(), 1)
    for k in range(0, n, 2):
        for q in (0, 1):
            st = _ry(st, params[k + q].expand(T), q)
        st = torch.stack([st[:, 0], st[:, 1].flip(-1)], 1)  # CNOT(0,1): flip q1 where q0 = 1
        for q in (0, 1):
            st = _ry(st, params[n + k + q].expand(T), q)
        st = torch.stack([st[:, :, 0], st[:, :, 1].flip(-1)], 2)  # CNOT(1,0): flip q0 where q1 = 1
    p = st ** 2
    if shots:
        idx = torch.multinomial(p.reshape(T, 4), shots, replacement=True, generator=generator)
        p = torch.zeros(T, 4, dtype=p.dtype, device=p.device).scatter_add_(
            1, idx, torch.ones_like(idx, dtype=p.dtype)).reshape(T, 2, 2) / shots
    return p[:, 0].sum(-1) - p[:, 1].sum(-1), p[:, :, 0].sum(-1) - p[:, :, 1].sum(-1)


class QDC:
    """Quantum STFT denoiser as in the original code: per-frame gate from the circuit, times a classical tilt
    bias = 0.9 - bias_tilt * f, mask clamped to [0.25, 1]. strength=0 makes the gate a constant 0.5 (no
    quantum influence); bias_tilt=0 removes the tilt. params default to zeros: the original never trained them."""

    def __init__(self, strength=0.9, bias_tilt=0.3, shots=1024, layers=2, params=None, angle_scale=1.0,
                 hicut_hz=2500.0, sr=16000, n_fft=512, hop=160, device="cuda"):
        self.strength, self.bias_tilt, self.shots, self.angle_scale = strength, bias_tilt, shots, angle_scale
        self.params = np.zeros(4 * layers, np.float32) if params is None else np.asarray(params, np.float32)
        self.hicut_hz, self.sr, self.n_fft, self.hop, self.device = hicut_hz, sr, n_fft, hop, device

    @torch.no_grad()
    def __call__(self, wav, generator=None):
        w = torch.as_tensor(wav, dtype=torch.float32, device=self.device)
        win = torch.hann_window(self.n_fft, device=self.device)
        S = torch.stft(w, n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=win, center=True,
                       return_complex=True)
        mag, phase = S.abs() + 1e-7, torch.angle(S)
        F = mag.shape[0]
        hi_bin = max(1, min(int((self.hicut_hz / (self.sr / 2.0)) * (F - 1)), F - 1))
        energy = (mag ** 2).sum(0)
        ratio = (mag[hi_bin:] ** 2).sum(0) / (energy + 1e-9)
        x0 = torch.log(energy + 1e-9)
        x0 = (x0 - x0.mean()) / (x0.std() + 1e-6)
        x1 = (ratio - ratio.mean()) / (ratio.std() + 1e-6)

        def to_angle(x):
            a = self.angle_scale * x.clamp(-2.0, 2.0) * (math.pi / 4)
            return a.clamp(-math.pi / 2 + 1e-4, math.pi / 2 - 1e-4)

        z0, z1 = qdc_circuit(to_angle(x0), to_angle(x1), self.params, self.shots, generator)
        gate = torch.sigmoid(self.strength * 0.5 * (z0 + z1)).to(mag.dtype)
        bias = 0.9 - self.bias_tilt * torch.linspace(0, 1, F, device=self.device, dtype=mag.dtype)
        mask = (bias[:, None] * gate[None, :]).clamp(0.25, 1.0)
        out = torch.istft((mag * mask) * torch.exp(1j * phase), n_fft=self.n_fft, hop_length=self.hop,
                          win_length=self.n_fft, window=win, center=True, length=len(w))
        return out.cpu().numpy().astype(np.float32)
