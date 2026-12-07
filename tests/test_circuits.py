import importlib.util
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

from hqcnn.circuits import NQ, THETA_AUDIT, circuit, qfeatures
from hqcnn.data import load

DEV = qml.device("default.qubit", wires=NQ)
RING = [(i, i + 1) for i in range(NQ - 1)] + [(NQ - 1, 0)]


@qml.qnode(DEV)
def pl_circuit(ang, theta):
    """The original circuit written gate by gate (encoding and theta[0] kept as separate RYs)."""
    for w in range(NQ):
        qml.RY(ang[:, w], wires=w)
        qml.RY(theta[0, w], wires=w)
    for c, t in RING:
        qml.CNOT([c, t])
    for layer in range(1, theta.shape[0]):
        for w in range(NQ):
            qml.RY(theta[layer, w], wires=w)
        for c, t in RING:
            qml.CNOT([c, t])
    return [qml.expval(qml.PauliZ(w)) for w in range(NQ)]


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_matches_pennylane_on_1000_random_pairs(layers):
    rng = np.random.default_rng(layers)
    n_theta, n_in = 100, 10  # 100 parameter sets x 10 inputs = 1000 pairs
    worst = 0.0
    for _ in range(n_theta):
        theta = rng.uniform(-np.pi, np.pi, (layers, NQ))
        ang = rng.uniform(-np.pi / 2, np.pi / 2, (n_in, NQ))
        ref = np.stack(pl_circuit(ang, theta), 1)
        ours = circuit(torch.from_numpy(ang), torch.from_numpy(theta)).numpy()
        worst = max(worst, np.abs(ref - ours).max())
    assert worst < 1e-6, f"max |diff| = {worst}"


def test_matches_audit_qsim_on_real_embeddings():
    spec = importlib.util.spec_from_file_location(
        "qsim", Path(__file__).resolve().parents[1] / "docs" / "reference" / "qsim.py")
    qsim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qsim)
    X, _, _ = load("train")
    X = X[::50]  # ~500 rows spread over all chunks
    ref = qsim.qfeatures(X, THETA_AUDIT)
    ours = qfeatures(X, THETA_AUDIT, device="cpu")
    assert np.abs(ref - ours).max() < 1e-6


def test_gradients_flow_to_theta():
    theta = torch.zeros(2, NQ, dtype=torch.float64, requires_grad=True)
    ang = torch.rand(4, NQ, dtype=torch.float64)
    circuit(ang, theta).sum().backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0
