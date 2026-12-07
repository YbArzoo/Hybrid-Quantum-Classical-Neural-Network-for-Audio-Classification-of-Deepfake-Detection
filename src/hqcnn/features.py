"""Fixed (untrained) classical feature maps with the same shape as the quantum one: 160-D -> 20 tiles x 8 -> 160.

Both start from the same per-tile angles as the circuit (circuits.to_angles), so only the map differs.
"""
import numpy as np
import torch

from hqcnn.circuits import NQ, to_angles


def _angles(X):
    return to_angles(torch.from_numpy(np.ascontiguousarray(X, np.float32)).reshape(-1, NQ)).numpy()


def lite_features(X, seed=688, layers=2):
    """The original repo's _LiteVQC fallback ('quantum-inspired', purely classical): per tile,
    v <- U (v + theta_l) for each layer, with U a random orthonormal 8x8 matrix, then tanh(cos(v)).
    Same rng call order as the original, so seed 688 gives the paper's exact map."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((NQ, NQ)))
    theta = rng.uniform(-0.1, 0.1, size=(layers, NQ))
    v = _angles(X)
    for t in theta:
        v = (v + t) @ U.T
    return np.tanh(np.cos(v)).astype(np.float32).reshape(len(X), -1)


def rff_features(X, seed=0):
    """Random Fourier features per tile: cos(W a + b), W ~ N(0, 1) (8x8, shared by all tiles), b ~ U(0, 2pi).
    The honest classical control for a fixed random feature map of the circuit's shape."""
    rng = np.random.default_rng(seed)
    W, b = rng.standard_normal((NQ, NQ)), rng.uniform(0, 2 * np.pi, NQ)
    return np.cos(_angles(X) @ W.T + b).astype(np.float32).reshape(len(X), -1)
