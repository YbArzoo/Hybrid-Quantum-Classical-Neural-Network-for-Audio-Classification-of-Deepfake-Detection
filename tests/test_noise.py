import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

from hqcnn.noise import QDC, add_awgn, add_reverb, qdc_circuit

REF = Path(__file__).resolve().parents[1] / "docs" / "reference"
DEV2 = qml.device("default.qubit", wires=2)


@qml.qnode(DEV2)
def pl_qdc(x, params, layers=2):
    """quantum_denoiser_v2.py's circuit, gate by gate (qiskit cx(c, t) = CNOT([c, t]); <Z_i> by wire label)."""
    n = 2 * layers
    for i in range(2):
        qml.RY(x[i], wires=i)
    for k in range(0, n, 2):
        for i in range(2):
            qml.RY(params[k + i], wires=i)
        qml.CNOT([0, 1])
        for i in range(2):
            qml.RY(params[n + k + i], wires=i)
        qml.CNOT([1, 0])
    return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]


def test_qdc_circuit_matches_pennylane():
    rng = np.random.default_rng(0)
    for _ in range(20):
        params = rng.uniform(-np.pi, np.pi, 8)
        x = rng.uniform(-np.pi / 2, np.pi / 2, (50, 2))
        ref = np.array([pl_qdc(xi, params) for xi in x])
        z0, z1 = qdc_circuit(torch.from_numpy(x[:, 0]), torch.from_numpy(x[:, 1]), params)
        assert np.abs(ref - np.stack([z0.numpy(), z1.numpy()], 1)).max() < 1e-10


def test_qdc_matches_original_denoiser():
    """Our vectorised QDC vs the original QuantumSTFTDenoiser, with its qiskit layer replaced by the analytic
    PennyLane circuit above (qiskit is not installed; shots only add sampling noise on top of this)."""
    stub = types.ModuleType("quantum_denoiser_v2_dataencoded")

    class Layer:
        def __init__(self, dim=2, shots=1024, layers=2):
            self.layers = layers

        def run(self, x, params):
            return [float(v) for v in pl_qdc(np.asarray(x, dtype=np.float64), params, self.layers)]

    stub.QuantumDenoisingLayer = Layer
    sys.modules["quantum_denoiser_v2_dataencoded"] = stub
    spec = importlib.util.spec_from_file_location("orig_qdc", REF / "quantum_stft_denoiser.py")
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    rng = np.random.default_rng(1)
    t = np.arange(16000) / 16000
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) * (t > 0.3) + 0.02 * rng.normal(size=t.size)).astype(np.float32)
    for strength, tilt in [(0.9, 0.3), (0.0, 0.3), (0.9, 0.0)]:
        o = orig.QuantumSTFTDenoiser()
        o.strength, o.bias_tilt = strength, tilt
        ref = o(torch.from_numpy(wav)).numpy()
        ours = QDC(strength=strength, bias_tilt=tilt, shots=None, device="cpu")(wav)
        assert np.abs(ref - ours).max() < 1e-5, (strength, tilt, np.abs(ref - ours).max())


def test_qdc_shots_are_seeded_and_close_to_analytic():
    rng = np.random.default_rng(2)
    wav = rng.normal(size=16000).astype(np.float32)
    g = lambda: torch.Generator().manual_seed(5)  # noqa: E731
    a, b = QDC(device="cpu")(wav, g()), QDC(device="cpu")(wav, g())
    assert np.array_equal(a, b)
    assert np.abs(a - QDC(shots=None, device="cpu")(wav)).max() < 0.05 * np.abs(wav).max()


def test_awgn_snr_and_reverb_peak():
    rng = np.random.default_rng(3)
    wav = rng.normal(size=48000).astype(np.float32)
    for snr in (0, 5, 10, 20):
        noisy = add_awgn(wav, snr, np.random.default_rng(snr))
        assert abs(10 * np.log10(np.mean(wav ** 2) / np.mean((noisy - wav) ** 2)) - snr) < 0.1
        assert np.array_equal(noisy, add_awgn(wav, snr, np.random.default_rng(snr)))  # seeded = reproducible
    rev = add_reverb(wav, np.random.default_rng(0))
    assert rev.shape == wav.shape and np.isclose(np.abs(rev).max(), np.abs(wav).max(), rtol=1e-5)


def test_zero_parameter_qdc_gate_is_a_closed_form_classical_function():
    """With the original's never-trained zero parameters: <Z0> = cos a cos b, <Z1> = cos a, so the per-frame gate
    is sigmoid(0.45 cos a (1 + cos b)) (strength 0.9)."""
    a, b = torch.rand(500, dtype=torch.float64) * 3 - 1.5, torch.rand(500, dtype=torch.float64) * 3 - 1.5
    z0, z1 = qdc_circuit(a, b, np.zeros(8))
    assert torch.allclose(z0, a.cos() * b.cos()) and torch.allclose(z1, a.cos())
