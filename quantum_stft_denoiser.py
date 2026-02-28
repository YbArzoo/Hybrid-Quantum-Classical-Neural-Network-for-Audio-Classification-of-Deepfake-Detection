# quantum_stft_denoiser.py
import math
import os
import numpy as np
import torch
import torch.nn as nn

try:
    from quantum_denoiser_v2_dataencoded import QuantumDenoisingLayer
except Exception:
    from quantum_denoiser_v2 import QuantumDenoisingLayer

class QuantumSTFTDenoiser(nn.Module):
    def __init__(self, sr=16000, n_fft=512, hop=160, win_len=512,
                 shots=128, layers=2, strength=0.9, angle_scale=1.0):
        super().__init__()
        # STFT / audio settings
        self.sr = sr
        self.n_fft, self.hop, self.win_len = n_fft, hop, win_len
        self.window = torch.hann_window(win_len)

        # Quantum layer (2-D input, your v2 circuit)
        self.q = QuantumDenoisingLayer(dim=2, shots=shots, layers=layers)

        # 2*dim*layers params expected; can be learned/tuned later or loaded from npy
        self.params = np.zeros(2 * 2 * layers, dtype=np.float32)

        # Tunables (env overrides defaults)
        self.strength     = float(os.environ.get("Q_STRENGTH",     strength))
        self.angle_scale  = float(os.environ.get("Q_ANGLE_SCALE",  angle_scale))
        self.bias_tilt    = float(os.environ.get("Q_BIAS_TILT",    "0.3"))   # 0.0–0.5 typical
        self.hicut_hz     = float(os.environ.get("Q_HICUT_HZ",     "2500"))  # high-band split
        self.gate_fn      = os.environ.get("Q_GATE_FN", "sigmoid")           # 'sigmoid'|'tanh'

        # Optional: load trained circuit params if provided
        params_npy = os.environ.get("Q_PARAMS_NPY")
        if params_npy and os.path.exists(params_npy):
            arr = np.load(params_npy).astype(np.float32)
            expected = 2 * 2 * layers
            if arr.size == expected:
                self.params = arr


    @torch.no_grad()
    def forward(self, wav_1d: torch.Tensor) -> torch.Tensor:
        """
        wav_1d: 1-D float tensor (CPU or GPU), 16 kHz mono.
        Returns denoised waveform with same length.
        """
        device = wav_1d.device
        win = self.window.to(device)

        # STFT
        S = torch.stft(
            wav_1d, n_fft=self.n_fft, hop_length=self.hop,
            win_length=self.win_len, window=win, center=True,
            return_complex=True
        )  # [F, T] complex
        mag = S.abs() + 1e-7
        phase = torch.angle(S)
        F, T = mag.shape

        # Two simple per-frame descriptors → x_vec (2D)
        #   x0 = log-energy of frame
        #   x1 = high-band energy ratio (e.g., >2.5 kHz)
        # Then scale to angles for your RY(x) encoding.
        # (Keep simple; you can refine later.)
        # Bins above ~2.5 kHz:
        hi_bin = int((self.hicut_hz / (self.sr / 2.0)) * (F - 1))
        hi_bin = max(1, min(hi_bin, F - 1))


        frame_energy = (mag**2).sum(0)                      # [T]
        hi_energy = (mag[hi_bin:, :]**2).sum(0)             # [T]
        ratio = (hi_energy / (frame_energy + 1e-9))         # [T]

        x0 = torch.log(frame_energy + 1e-9)
        x0 = (x0 - x0.mean()) / (x0.std() + 1e-6)           # ~N(0,1)
        x1 = (ratio - ratio.mean()) / (ratio.std() + 1e-6)

        # To angles for your circuit: clamp to [-pi/2, pi/2] with optional scale
        def to_angle(x):
            a = self.angle_scale * x.clamp(-2.0, 2.0) * (math.pi/4)  # conservative range
            return a.clamp(-math.pi/2 + 1e-4, math.pi/2 - 1e-4)

        x0a = to_angle(x0).cpu().numpy()
        x1a = to_angle(x1).cpu().numpy()

        # Run your 2-qubit circuit per frame to get ⟨Z0⟩, ⟨Z1⟩ → gate in [0,1]
        # Run your 2-qubit circuit per frame to get ⟨Z0⟩, ⟨Z1⟩ → gate in [0,1]
        gate = np.empty(T, dtype=np.float32)
        for t in range(T):
            z0, z1 = self.q.run([x0a[t], x1a[t]], self.params)
            s = 0.5 * (z0 + z1)  # [-1, 1]
            if self.gate_fn == "tanh":
                g = 0.5 * (1.0 + math.tanh(self.strength * s))
            else:
                g = 1.0 / (1.0 + math.exp(-self.strength * s))  # sigmoid
            gate[t] = float(g)

        # convert NumPy -> torch before using unsqueeze
        gate = torch.as_tensor(gate, device=device, dtype=mag.dtype)


        # Expand to frequency bins with mild low→high tilt (speech bias)
        f = torch.linspace(0, 1, F, device=device, dtype=mag.dtype)

        bias = 0.9 - self.bias_tilt * f               # stronger keep for low freqs if tilt>0
        mask = (bias.unsqueeze(1) * gate.unsqueeze(0)).clamp(0.25, 1.0)  # [F,T]


        S_d = (mag * mask) * torch.exp(1j * phase)
        wav_d = torch.istft(
            S_d, n_fft=self.n_fft, hop_length=self.hop,
            win_length=self.win_len, window=win, center=True, length=wav_1d.numel()
        )
        return wav_d
