"""Torch statevector simulator for the 8-qubit tile circuit (port of docs/reference/qsim.py).

Circuit per tile: RY(x_w + theta[0, w]) on each wire -> CNOT ring -> for l >= 1: RY(theta[l, w]) -> CNOT ring
-> <Z_w>. Wire 0 is the most significant bit (PennyLane convention). Verified against PennyLane
default.qubit in tests/test_circuits.py.
shortcut: real amplitudes only (RY + CNOT keep the state real); switch to complex if RZ is added in Phase 3.
"""
import math

import numpy as np
import torch

NQ = 8
_IDX = torch.arange(2**NQ)


def _bit(idx, w):
    return (idx >> (NQ - 1 - w)) & 1


def _ring_perm():
    ring = _IDX.clone()
    for c, t in [(i, i + 1) for i in range(NQ - 1)] + [(NQ - 1, 0)]:
        p = _IDX ^ (_bit(_IDX, c) << (NQ - 1 - t))  # CNOT(c, t): flip t where c is 1
        ring = ring[p]  # applied in order: new_state[j] = old_state[p[j]]
    return ring


RING = _ring_perm()
ZSIGN = torch.stack([1 - 2 * _bit(_IDX, w) for w in range(NQ)], 1).double()  # (256, 8)


ANG_MAX = math.pi / 2 - 1e-4


def standardise(x8):
    """Per-tile (per row of 8) standardisation, float32 as in the original. Uses no statistics from data."""
    x8 = x8.float()
    return (x8 - x8.mean(-1, keepdim=True)) / (x8.std(-1, keepdim=True, unbiased=False) + 1e-6)


def to_angles(x8):
    """Per-tile standardisation, then x*pi/4 clipped to +-(pi/2 - 1e-4), as in the original."""
    return torch.clamp(standardise(x8) * (math.pi / 4), -ANG_MAX, ANG_MAX)


def _product_state(ang):
    c, s = torch.cos(ang / 2), torch.sin(ang / 2)
    st = torch.ones(ang.shape[0], 1, dtype=ang.dtype, device=ang.device)
    for w in range(NQ):
        q = torch.stack([c[:, w], s[:, w]], 1)
        st = (st[:, :, None] * q[:, None, :]).reshape(ang.shape[0], -1)
    return st


def _ry_all(st, th):
    m = st.shape[0]
    t = st.reshape([m] + [2] * NQ)
    for w in range(NQ):
        a, b = t.select(w + 1, 0), t.select(w + 1, 1)
        c, s = torch.cos(th[..., w] / 2), torch.sin(th[..., w] / 2)
        if c.ndim:  # per-row angles (M,) -> broadcast over the remaining qubit axes
            c, s = c.view(-1, *[1] * (a.ndim - 1)), s.view(-1, *[1] * (a.ndim - 1))
        t = torch.stack([c * a - s * b, s * a + c * b], dim=w + 1)
    return t.reshape(m, -1)


def circuit(ang, theta):
    """ang (M, 8) angles, theta (L, 8) shared or (M, L, 8) per row -> (M, 8) analytic <Z_w>.

    Differentiable in both. L counts RY layers including the one merged with the encoding (original: L=2).
    """
    ring = RING.to(ang.device)
    st = _product_state(ang + theta[..., 0, :])[:, ring]
    for layer in range(1, theta.shape[-2]):
        st = _ry_all(st, theta[..., layer, :])[:, ring]
    return (st**2) @ ZSIGN.to(device=ang.device, dtype=st.dtype)


def qfeatures(X, theta, device="cuda", chunk=200_000):
    """X (N, 160) numpy -> (N, 160) float32 features: 20 tiles x 8 qubits, shared theta.

    device='cuda' raises if CUDA is missing (no silent CPU fallback); pass 'cpu' explicitly to opt out.
    """
    n, d = X.shape
    assert d % NQ == 0, f"dim {d} not a multiple of {NQ}"
    tiles = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).reshape(-1, NQ)
    th = torch.as_tensor(theta, dtype=torch.float64, device=device)
    out = torch.empty(tiles.shape[0], NQ, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(tiles), chunk):
            ang = to_angles(tiles[i:i + chunk].to(device)).double()
            out[i:i + chunk] = circuit(ang, th).float().cpu()
    return out.reshape(n, d).numpy()


# the audit's fixed, never-trained circuit parameters
THETA_AUDIT = np.random.default_rng(688).uniform(-0.1, 0.1, size=(2, NQ))
