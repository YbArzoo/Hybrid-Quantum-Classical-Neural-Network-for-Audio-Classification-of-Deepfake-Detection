# qd_adapter.py
import numpy as np

def _get_backend():
    # Fast Aer if available, else pure-Python basic_simulator
    try:
        from qiskit_aer import Aer
        return Aer.get_backend("aer_simulator")
    except Exception:
        from qiskit.providers.basic_provider import BasicProvider
        return BasicProvider().get_backend("basic_simulator")

class _QD2:
    """2D block: angle-encode -> small variational RY + light entanglement -> measure Z."""
    def __init__(self, shots=512, layers=1, backend=None):
        from qiskit.circuit import QuantumCircuit, ParameterVector
        from qiskit.compiler import transpile

        self.dim = 2
        self.layers = layers
        self.shots = shots
        self.backend = backend or _get_backend()

        self.x = ParameterVector("x", 2)                    # inputs
        self.theta = ParameterVector("th", 2*layers)         # small trainables
        self.phi   = ParameterVector("ph", 2*layers)

        qc = QuantumCircuit(2, 2)
        # data encoding
        qc.ry(self.x[0], 0)
        qc.ry(self.x[1], 1)

        k = 0
        for _ in range(layers):
            # local small rotations
            qc.ry(self.theta[k + 0], 0)
            qc.ry(self.theta[k + 1], 1)
            # *light* entanglement (one CNOT is enough)
            qc.cx(0, 1)
            # more small local rotations
            qc.ry(self.phi[k + 0], 0)
            qc.ry(self.phi[k + 1], 1)
            k += 2

        qc.measure([0, 1], [0, 1])
        self.qc = qc
        self.tcirc = transpile(self.qc, self.backend, optimization_level=1)

        # Small default params (near-identity)
        tiny = 0.05
        self.default_params = np.array(
            [ tiny, -tiny ] * layers + [ -tiny, tiny ] * layers,
            dtype=float
        )  # length = 4*layers (theta then phi)

    @staticmethod
    def _z_from_counts(counts, shots, bit_index):
        # measure([0,1],[0,1]) -> counts keys are '00','01','10','11'
        # bit 0 (right char) = qubit 0 ; bit 1 (left char) = qubit 1
        p0 = sum(c for b, c in counts.items() if b[1-bit_index] == '0') / shots
        return (p0 - (1.0 - p0))

    def run(self, x2, params=None):
        # x2 shape (2,), params length 4*layers (theta..., phi...)
        if params is None:
            params = self.default_params
        n = 2*self.layers
        th, ph = params[:n], params[n:]

        bind = {}
        bind[self.x[0]] = float(x2[0])
        bind[self.x[1]] = float(x2[1])
        for i in range(n):
            bind[self.theta[i]] = float(th[i])
            bind[self.phi[i]]   = float(ph[i])

        result = self.backend.run(self.tcirc.assign_parameters(bind), shots=self.shots).result()
        counts = result.get_counts()
        return np.array([self._z_from_counts(counts, self.shots, 0),
                         self._z_from_counts(counts, self.shots, 1)], dtype=float)

def quantum_map(Z, shots=512, layers=1, angle_scale="auto", blend=0.3, clip=np.pi/2):
    """
    Z : (N, D) PCA features, D must be even (processed in 2D blocks)
    shots : simulator shots (512–2048 recommended)
    layers: 1–2 recommended for speed
    angle_scale:
        - "auto": scale so that the 95th percentile of |values| maps to ~pi/4
        - float : constant multiplier applied to all inputs
    blend : 0..1 -> out = (1-blend)*x + blend*q(x)
    clip  : radian clip for safety
    """
    Z = np.asarray(Z, dtype=float)
    assert Z.shape[1] % 2 == 0, "PCA dim must be even for 2D blocking"
    N, D = Z.shape

    # pick scale
    if angle_scale == "auto":
        p95 = np.percentile(np.abs(Z), 95) + 1e-8
        scale = (np.pi/4.0) / p95   # map big values to ~pi/4
    else:
        scale = float(angle_scale)

    backend = _get_backend()
    qblock = _QD2(shots=shots, layers=layers, backend=backend)

    out = np.empty_like(Z)
    for i in range(0, D, 2):
        xb = Z[:, i:i+2] * scale
        np.clip(xb, -clip, clip, out=xb)

        qb = np.empty_like(xb)
        for n in range(N):
            qb[n] = qblock.run(xb[n])
        # blend with original unscaled features
        out[:, i:i+2] = (1.0 - blend) * Z[:, i:i+2] + blend * qb
    return out

def load_qdenoiser(shots=512, layers=1, angle_scale="auto", blend=0.3):
    """Factory returning a callable f(Z)->Z' with fixed hyperparams."""
    return lambda Z: quantum_map(Z, shots=shots, layers=layers,
                                 angle_scale=angle_scale, blend=blend)
