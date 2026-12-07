import numpy as np
import torch

from hqcnn.circuits import THETA_AUDIT, qfeatures
from hqcnn.heads import QuantumHead, n_trainable, prepare


def _x(n=64):
    return np.random.default_rng(0).gamma(2.0, 1.0, (n, 160)).astype(np.float32)


def test_head_features_match_phase1_path():
    X = _x()
    h = QuantumHead(layers=2)
    h.theta.data = torch.tensor(THETA_AUDIT, dtype=torch.float32)
    ours = h.features(prepare(X, "cpu")).detach().numpy()
    assert np.abs(ours - qfeatures(X, THETA_AUDIT, device="cpu")).max() < 1e-5


def test_per_tile_with_equal_thetas_equals_shared():
    X = prepare(_x(), "cpu")
    shared, tiled = QuantumHead(layers=3), QuantumHead(layers=3, per_tile=True)
    tiled.theta.data = shared.theta.data.expand(20, 3, 8).clone()
    assert torch.allclose(shared.features(X), tiled.features(X), atol=1e-6)


def test_parameter_counts_include_biases():
    assert n_trainable(QuantumHead(layers=2)) == 2 * 8 + 160 + 1
    assert n_trainable(QuantumHead(layers=2, train_theta=False)) == 161
    assert n_trainable(QuantumHead(layers=4, per_tile=True, learn_scale=True)) == 20 * 4 * 8 + 160 + 161


def test_mlp_param_counts_match_quantum_budgets():
    from hqcnn.heads import MLPHead
    assert [n_trainable(MLPHead(h)) for h in range(7)] == [161, 163, 325, 487, 649, 811, 973]
    assert MLPHead(2)(prepare(_x(5), "cpu")).shape == (5,)  # accepts tiles (B,20,8) or flat (B,160)


def test_fixed_feature_maps_shape_and_determinism():
    from hqcnn.features import lite_features, rff_features
    X = _x(10)
    for f in (lite_features, rff_features):
        a, b = f(X), f(X)
        assert a.shape == (10, 160) and np.array_equal(a, b) and np.abs(a).max() <= 1
    assert not np.array_equal(rff_features(X, 0), rff_features(X, 1))
