# quantum_denoiser_v2_dataencoded.py (patch for v2)


from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.compiler import transpile


def _get_backend(name: str = "aer_simulator"):
    """Return Aer if available; otherwise fall back to the pure-Python basic simulator."""
    try:
        from qiskit_aer import Aer
        return Aer.get_backend(name)
    except Exception:
        from qiskit.providers.basic_provider import BasicProvider
        # BasicProvider doesn’t have aer_simulator; use its basic_simulator
        return BasicProvider().get_backend("basic_simulator")


class QuantumDenoisingLayer:
    def __init__(self, dim=2, backend_name="aer_simulator", shots=1024, layers=2):
        assert dim in (2,), "This v2 patch shows 2D; tile multiple blocks for 4–8D."
        self.dim = dim
        self.layers = layers
        self.shots = shots

        # trainable params (per-qubit per-layer)
        self.theta = ParameterVector("theta", dim*layers)
        self.phi   = ParameterVector("phi",   dim*layers)

        # input placeholders (angle-encoded)
        self.x = ParameterVector("x", dim)

        self.backend = _get_backend(backend_name)

        self.circuit = self._create_circuit()
        self.tcirc = transpile(self.circuit, self.backend, optimization_level=1)

    def _create_circuit(self):
        qc = QuantumCircuit(self.dim, self.dim)

        # --- Data encoding (ADD THIS) ---
        for i in range(self.dim):
            qc.ry(self.x[i], i)

        # --- Variational denoising blocks (your v2 spirit) ---
        k = 0
        for _ in range(self.layers):
            # local rotations
            for i in range(self.dim):
                qc.ry(self.theta[k + i], i)
            # entangle
            qc.cx(0, 1)
            # more local rotations
            for i in range(self.dim):
                qc.ry(self.phi[k + i], i)
            # reverse entangle (optional)
            qc.cx(1, 0)
            k += self.dim

        # measure both qubits
        qc.measure([0, 1], [0, 1])
        return qc

    @staticmethod
    def _z_from_counts_single(counts, shots, bit_index):
        # ⟨Zi⟩ from counts with measure([0,1],[0,1]) -> c0 is q0 (right char), c1 is q1 (left char)
        # For Zi: prob(0) - prob(1) on that bit
        p0 = sum(c for b, c in counts.items() if b[1-bit_index] == '0') / shots
        p1 = 1.0 - p0
        return p0 - p1  # in [-1, 1]

    def run(self, x_vec, params):
        """
        x_vec: length-2 PCA slice (already scaled to a sensible angle range)
        params: concatenation of theta and phi (length = 2*dim*layers)
        returns: denoised 2D vector [<Z0>, <Z1>]
        """
        bind = {}
        # bind inputs
        for i in range(self.dim):
            bind[self.x[i]] = float(x_vec[i])
        # bind trainables
        n = self.dim * self.layers
        for i in range(n):
            bind[self.theta[i]] = float(params[i])
            bind[self.phi[i]]   = float(params[n + i])

        result = self.backend.run(self.tcirc.assign_parameters(bind), shots=self.shots).result()
        counts = result.get_counts()
        z0 = self._z_from_counts_single(counts, self.shots, bit_index=0)  # ⟨Z0⟩
        z1 = self._z_from_counts_single(counts, self.shots, bit_index=1)  # ⟨Z1⟩
        return [z0, z1]  # vector output
