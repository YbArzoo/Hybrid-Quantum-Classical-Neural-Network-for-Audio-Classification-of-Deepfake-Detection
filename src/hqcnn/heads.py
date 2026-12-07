"""Trainable heads on the frozen 160-D embedding."""
import math

import torch
from torch import nn

from hqcnn.circuits import ANG_MAX, NQ, ZSIGN, probs, shot_expvals, standardise

N_TILES = 20


def prepare(X, device="cuda"):
    """(N, 160) numpy -> standardised tiles (N, 20, 8) float32 on device. Row-wise, so nothing is fit on data."""
    return standardise(torch.as_tensor(X, device=device).reshape(len(X), N_TILES, NQ))


class QuantumHead(nn.Module):
    """Tiles -> angle x*scale (clipped to +-pi/2) -> L RY layers with CNOT rings -> <Z> (160) -> linear -> logit.

    per_tile: one theta per tile (20*L*8) instead of shared (L*8). learn_scale: per-tile, per-qubit encoding
    scale (160 params) starting at the original pi/4. train_theta=False freezes the circuit (untrained control).
    theta starts at uniform(-0.1, 0.1) like the original.
    shots: None = analytic <Z>; an int = <Z> estimated from that many measurements per tile circuit (Phase 5),
    with a straight-through gradient (forward uses the sampled value, backward the analytic one).
    """

    def __init__(self, layers=2, per_tile=False, learn_scale=False, train_theta=True, reupload=False, rz=False):
        super().__init__()
        shape = (N_TILES, layers, NQ) if per_tile else (layers, NQ)
        self.theta = nn.Parameter(torch.empty(shape).uniform_(-0.1, 0.1), requires_grad=train_theta)
        self.scale = nn.Parameter(torch.full((N_TILES, NQ), math.pi / 4), requires_grad=learn_scale)
        self.readout = nn.Linear(N_TILES * NQ, 1)
        self.per_tile, self.reupload, self.shots = per_tile, reupload, None
        self.phi = None  # RZ angles (L-1 layers); created last so configs without RZ initialise exactly as before
        if rz:
            assert layers >= 2, "RZ needs a non-final layer"
            pshape = (N_TILES, layers - 1, NQ) if per_tile else (layers - 1, NQ)
            self.phi = nn.Parameter(torch.empty(pshape).uniform_(-0.1, 0.1), requires_grad=train_theta)

    def _rows(self, p, b):
        """Per-tile parameters (20, ...) -> one copy per row of the (b*20)-row batch."""
        return p.expand(b, *p.shape).reshape(b * N_TILES, *p.shape[1:]) if self.per_tile else p

    def features(self, z):
        b = z.shape[0]
        ang = torch.clamp(z * self.scale, -ANG_MAX, ANG_MAX).reshape(b * N_TILES, NQ)
        phi = None if self.phi is None else self._rows(self.phi, b)
        p = probs(ang, self._rows(self.theta, b), phi, self.reupload)
        e = p @ ZSIGN.to(p)
        if self.shots:
            e = e + (shot_expvals(p.detach(), self.shots) - e).detach()
        return e.reshape(b, N_TILES * NQ)

    def forward(self, z):
        return self.readout(self.features(z)).squeeze(-1)


class MLPHead(nn.Module):
    """Classical head on the flattened 160-D input: logistic (hidden=0, 161 params) or 160 -> hidden (tanh) -> 1
    (162*hidden + 1 params)."""

    def __init__(self, hidden=0):
        super().__init__()
        d = N_TILES * NQ
        self.net = nn.Linear(d, 1) if hidden == 0 else nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x.reshape(len(x), -1)).squeeze(-1)


def n_trainable(model):
    """Every trained parameter, biases included (PLAN rule 5)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
