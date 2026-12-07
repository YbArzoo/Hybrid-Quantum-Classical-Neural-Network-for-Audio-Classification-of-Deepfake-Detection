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


@qml.qnode(DEV, interface="torch", diff_method="parameter-shift")
def pl_variant(ang, theta, phi, reupload):
    """Re-uploading / RZ variants, gate by gate: layer l = RY(x) if l==0 or reupload, RY(theta_l), RZ(phi_l) if
    l < L-1, CNOT ring."""
    L = theta.shape[0]
    for layer in range(L):
        for w in range(NQ):
            if layer == 0 or reupload:
                qml.RY(ang[:, w], wires=w)
            qml.RY(theta[layer, w], wires=w)
            if phi is not None and layer < L - 1:
                qml.RZ(phi[layer, w], wires=w)
        for c, t in RING:
            qml.CNOT([c, t])
    return [qml.expval(qml.PauliZ(w)) for w in range(NQ)]


@pytest.mark.parametrize("layers", [2, 3])
@pytest.mark.parametrize("reupload,rz", [(True, False), (False, True), (True, True)])
def test_variants_match_pennylane_on_1000_pairs(layers, reupload, rz):
    rng = np.random.default_rng(10 * layers + 2 * reupload + rz)
    worst = 0.0
    for _ in range(100):  # 100 parameter sets x 10 inputs
        ang = torch.from_numpy(rng.uniform(-np.pi / 2, np.pi / 2, (10, NQ)))
        theta = torch.from_numpy(rng.uniform(-np.pi, np.pi, (layers, NQ)))
        phi = torch.from_numpy(rng.uniform(-np.pi, np.pi, (layers - 1, NQ))) if rz else None
        ref = torch.stack(pl_variant(ang, theta, phi, reupload), 1)
        worst = max(worst, (ref - circuit(ang, theta, phi, reupload)).abs().max().item())
    assert worst < 1e-6, worst


def test_rz_gradients_match_pennylane_parameter_shift():
    rng = np.random.default_rng(11)
    for _ in range(3):
        ang = torch.from_numpy(rng.uniform(-np.pi / 2, np.pi / 2, (1, NQ)))
        theta = torch.from_numpy(rng.uniform(-np.pi, np.pi, (3, NQ)))
        w = torch.from_numpy(rng.normal(size=NQ))
        ph_ref = torch.tensor(rng.uniform(-np.pi, np.pi, (2, NQ)), requires_grad=True)
        ph_ours = ph_ref.detach().clone().requires_grad_(True)
        (torch.stack(pl_variant(ang, theta, ph_ref, True), 1)[0] @ w).backward()
        (circuit(ang, theta, ph_ours, True)[0] @ w).backward()
        assert torch.allclose(ph_ref.grad, ph_ours.grad, atol=1e-6), (ph_ref.grad - ph_ours.grad).abs().max()


def test_per_row_theta_matches_pennylane():
    rng = np.random.default_rng(7)
    ang = rng.uniform(-np.pi / 2, np.pi / 2, (20, NQ))
    theta = rng.uniform(-np.pi, np.pi, (20, 3, NQ))  # a different theta for every row
    ours = circuit(torch.from_numpy(ang), torch.from_numpy(theta)).numpy()
    ref = np.stack([np.stack(pl_circuit(ang[i:i + 1], theta[i]), 1)[0] for i in range(20)])
    assert np.abs(ref - ours).max() < 1e-6


def test_gradients_match_pennylane_parameter_shift():
    pl = qml.QNode(pl_circuit.func, DEV, interface="torch", diff_method="parameter-shift")
    rng = np.random.default_rng(3)
    for _ in range(5):
        ang = torch.from_numpy(rng.uniform(-np.pi / 2, np.pi / 2, (1, NQ)))
        w = torch.from_numpy(rng.normal(size=NQ))  # random read-out weights -> scalar loss
        th_ref = torch.tensor(rng.uniform(-np.pi, np.pi, (3, NQ)), requires_grad=True)
        th_ours = th_ref.detach().clone().requires_grad_(True)
        (torch.stack(pl(ang, th_ref), 1)[0] @ w).backward()
        (circuit(ang, th_ours)[0] @ w).backward()
        assert torch.allclose(th_ref.grad, th_ours.grad, atol=1e-6), (th_ref.grad - th_ours.grad).abs().max()


def test_float32_is_within_1e6_of_float64():
    rng = np.random.default_rng(5)
    ang = torch.from_numpy(rng.uniform(-np.pi / 2, np.pi / 2, (1000, NQ)))
    theta = torch.from_numpy(rng.uniform(-np.pi, np.pi, (4, NQ)))
    diff = (circuit(ang.float(), theta.float()).double() - circuit(ang, theta)).abs().max()
    assert diff < 1e-6, diff


def test_gradients_flow_to_theta():
    theta = torch.zeros(2, NQ, dtype=torch.float64, requires_grad=True)
    ang = torch.rand(4, NQ, dtype=torch.float64)
    circuit(ang, theta).sum().backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0


def test_shot_expvals_unbiased_with_binomial_variance():
    from hqcnn.circuits import probs, shot_expvals
    torch.manual_seed(0)
    rng = np.random.default_rng(13)
    ang = torch.from_numpy(rng.uniform(-np.pi / 2, np.pi / 2, (4, NQ)))
    theta = torch.from_numpy(rng.uniform(-np.pi, np.pi, (2, NQ)))
    p, exact = probs(ang, theta), circuit(ang, theta)
    shots, reps = 256, 4000
    est = shot_expvals(p.repeat(reps, 1), shots, max_samples=2**22).reshape(reps, 4, NQ)
    var = (1 - exact ** 2) / shots  # each wire's outcome is +-1 with mean <Z>
    assert ((est.mean(0) - exact).abs() < 5 * (var / reps).sqrt() + 1e-9).all()
    assert torch.allclose(est.var(0), var, rtol=0.15, atol=1e-6)
    assert torch.equal(est * shots % 2, (shots * torch.ones_like(est)) % 2)  # counts are integers: S*<Z> has S's parity


def test_shot_head_gradient_is_analytic_and_forward_is_sampled():
    from hqcnn.heads import QuantumHead
    torch.manual_seed(1)
    z = torch.randn(6, 20, NQ)
    head = QuantumHead(layers=2).double()
    g_an = torch.autograd.grad(head(z.double()).sum(), head.theta)[0]
    head.shots = 64
    out = head(z.double())
    g_sh = torch.autograd.grad(out.sum(), head.theta)[0]
    assert torch.allclose(g_an, g_sh)
    k = head.features(z.double()) * 64  # forward is the sampled estimate: 64 * <Z> is an even integer
    assert torch.allclose(k, k.round()) and (k.round() % 2 == 0).all()
    head.shots = None
    assert not torch.allclose(out, head(z.double()))
