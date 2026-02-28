# q_eval_pqc_v3.py
# Two well-cited PQC heads: VQC (Schuld & Killoran '19) and SEL (Benedetti '19).
# Usage pattern:
#   from q_eval_pqc_v3 import QuantumHeadV3
#   pqc = QuantumHeadV3(mode="vqc", n_qubits=8, layers=2, tiles=8, angle_scale=0.8, seed=688)
#   Z = pqc.transform(X64)   # X64 shape: (N, 64) -> Z shape: (N, tiles*n_qubits)

import numpy as np

# Try PennyLane first (simple + fast). Fall back to a tiny numpy simulator if missing.
_PL_OK = False
try:
    import pennylane as qml
    _PL_OK = True
except Exception:
    _PL_OK = False


def _chunk_tiles(X, tile_dim):
    """Split each sample into tiles of tile_dim (pad with zeros if needed)."""
    N, D = X.shape
    tiles = int(np.ceil(D / tile_dim))
    P = tiles * tile_dim
    if P != D:
        Xp = np.zeros((N, P), dtype=np.float32)
        Xp[:, :D] = X
        X = Xp
    return X.reshape(N, tiles, tile_dim), tiles


class _PLVQC:
    """PennyLane implementation for VQC/SEL with ring entanglement."""
    def __init__(self, mode="vqc", n_qubits=8, layers=2, shots=None, seed=688):
        assert mode in ("vqc", "sel")
        self.mode = mode
        self.n_qubits = n_qubits
        self.layers = layers
        self.shots = shots
        self.rng = np.random.default_rng(seed)

        dev_kwargs = {"wires": n_qubits}
        if shots is not None:
            dev_kwargs["shots"] = int(shots)
        self.dev = qml.device("default.qubit", **dev_kwargs)

        # parameter shapes:
        # VQC: only "trainable" single-angle per qubit per layer for RY
        # SEL : two angles per qubit per layer (RY, RZ)
        if mode == "vqc":
            self.theta = self.rng.uniform(-0.1, 0.1, size=(layers, n_qubits))
        else:
            self.theta = self.rng.uniform(-0.1, 0.1, size=(layers, n_qubits, 2))

        @qml.qnode(self.dev)
        def _circuit(x, theta):
            # x: (n_qubits,) already scaled to angles
            # Encode (angle encoding)
            for i in range(n_qubits):
                qml.RY(x[i], wires=i)

            # Layers
            if mode == "vqc":
                for L in range(layers):
                    # local RY with trainable theta
                    for i in range(n_qubits):
                        qml.RY(theta[L, i], wires=i)
                    # ring entanglement
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                    qml.CNOT(wires=[n_qubits - 1, 0])
            else:  # SEL
                for L in range(layers):
                    for i in range(n_qubits):
                        qml.RY(theta[L, i, 0], wires=i)
                        qml.RZ(theta[L, i, 1], wires=i)
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                    qml.CNOT(wires=[n_qubits - 1, 0])

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self._qnode = _circuit

    def expvals(self, x_angles):
        # x_angles: (n_qubits,)
        return np.asarray(self._qnode(x_angles, self.theta), dtype=np.float32)


class _LiteVQC:
    """Lightweight numpy 'quantum-inspired' backup (no PennyLane)."""
    def __init__(self, mode="vqc", n_qubits=8, layers=2, seed=688):
        assert mode in ("vqc", "sel")
        self.mode = mode
        self.n_qubits = n_qubits
        self.layers = layers
        self.rng = np.random.default_rng(seed)
        # Random orthonormal projection to emulate entanglement mixing
        W = self.rng.standard_normal((n_qubits, n_qubits))
        # QR to get orthonormal basis
        self.U, _ = np.linalg.qr(W)
        if mode == "vqc":
            self.theta = self.rng.uniform(-0.1, 0.1, size=(layers, n_qubits))
        else:
            self.theta = self.rng.uniform(-0.1, 0.1, size=(layers, n_qubits, 2))

    def expvals(self, x_angles):
        # crude emulation: rotate by angles, mix with U, squash by cos
        v = x_angles.copy()
        for L in range(self.layers):
            if self.mode == "vqc":
                v = v + self.theta[L]
            else:
                v = v + self.theta[L, :, 0] + 0.5 * self.theta[L, :, 1]
            v = self.U @ v
        return np.tanh(np.cos(v)).astype(np.float32)


class QuantumHeadV3:
    """
    PQC head that maps 64-D inputs to (tiles * n_qubits)-D quantum features via tile-wise VQC/SEL.
    """
    def __init__(
        self,
        mode="vqc",           # "vqc" or "sel"
        n_qubits=8,           # qubits per tile
        layers=2,             # ansatz depth
        tiles=8,              # 64 -> tiles * n_qubits (tile_dim = n_qubits)
        angle_scale=0.8,      # scale for input -> angle
        shots=None,           # if PennyLane available, you can set shots (None = analytic)
        seed=688,
    ):
        assert n_qubits > 0 and tiles > 0
        self.mode = mode
        self.n_qubits = n_qubits
        self.layers = layers
        self.tiles = tiles
        self.angle_scale = float(angle_scale)
        self.shots = shots
        self.seed = seed

        # Backend:
        if _PL_OK:
            self.backend = _PLVQC(mode=mode, n_qubits=n_qubits, layers=layers, shots=shots, seed=seed)
        else:
            self.backend = _LiteVQC(mode=mode, n_qubits=n_qubits, layers=layers, seed=seed)

    def _to_angles(self, x_tile):
        # x_tile: (..., n_qubits), standardize and map to angles in [-pi/2, pi/2]
        x = x_tile
        x = (x - x.mean()) / (x.std() + 1e-6)
        a = np.clip(self.angle_scale * x * (np.pi / 4.0), -np.pi / 2 + 1e-4, np.pi / 2 - 1e-4)
        return a.astype(np.float32)

    def transform(self, X64: np.ndarray) -> np.ndarray:
        """X64: (N, 64)  ->  Z: (N, tiles * n_qubits)"""
        assert X64.ndim == 2, "Expected 2D array"
        N, D = X64.shape
        # Determine tile_dim from qubits:
        tile_dim = self.n_qubits  # angle encoding uses 1 feature per qubit
        Xtiles, tiles = _chunk_tiles(X64, tile_dim)
        if tiles != self.tiles:
            # If your PCA dim doesn't divide evenly, we pad; we still emit declared tiles.
            self.tiles = tiles  # align with actual

        Z = np.empty((N, tiles * self.n_qubits), dtype=np.float32)
        w = 0
        for t in range(tiles):
            for n in range(N):
                ang = self._to_angles(Xtiles[n, t, :self.n_qubits])
                ez = self.backend.expvals(ang)  # (n_qubits,)
                Z[n, w:w + self.n_qubits] = ez
            w += self.n_qubits
        return Z
