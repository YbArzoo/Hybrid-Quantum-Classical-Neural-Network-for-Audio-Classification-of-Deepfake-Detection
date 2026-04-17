
import os, glob, joblib
import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score
from q_eval_pqc_v3 import QuantumHeadV3


IBM_TOKEN = "liLUzsRkr9V5djayU" #removed the actual token for security purpose!
BACKEND_NAME = "ibm_kingston"

def main():
    print("Locating clean evaluation features...")
    z_files = sorted(glob.glob("eval_embeddings/Z_*.npy"))
    y_files = sorted(glob.glob("eval_embeddings/y_*.npy"))
    
    if not z_files:
        raise FileNotFoundError("Could not find any Z_*.npy files in eval_embeddings folder!")

    print(f"Loading 200 samples from {os.path.basename(z_files[0])}...")
    Z_eval = np.load(z_files[0])[:200]
    y_eval = np.load(y_files[0])[:200]

    print("Loading trained Quantum Inferpack...")
    inferpack = joblib.load("artifacts/vqc_compact_inferpack_new.joblib")
    config = inferpack["pqc_config"]
    classifier = inferpack["classifier"]

    # ==========================================
    #LOCAL SIMULATOR (Baseline)
    # ==========================================
    print("\n--- Running on default.qubit (Simulator) ---")
    pqc_sim = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=config["layers"], 
        tiles=config["tiles"], angle_scale=1.0, shots=1024 
    )
    
    Q_sim = pqc_sim.transform(Z_eval)
    y_pred_sim = classifier.predict(Q_sim)
    acc_sim = accuracy_score(y_eval, y_pred_sim)
    print(f"Simulator Accuracy (200 samples): {acc_sim * 100:.2f}%")

    # ==========================================
    # REAL IBM HARDWARE
    # ==========================================
    print(f"\n--- Connecting to IBM Quantum Cloud ---")
    print("Warning: This may take a while depending on IBM Cloud queue times!")
    
    
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=IBM_TOKEN)
    
    print(f"Requesting backend: {BACKEND_NAME}...")
    backend = service.backend(BACKEND_NAME)

    
    dev_ibm = qml.device(
        'qiskit.remote', 
        wires=8, 
        backend=backend, 
        shots=1024
    )

    
    pqc_ibm = QuantumHeadV3(
        mode="vqc", n_qubits=8, layers=config["layers"], 
        tiles=config["tiles"], angle_scale=1.0, shots=1024
    )
    pqc_ibm.dev = dev_ibm 

    print("Sending circuits to IBM Cloud... (Please wait. Do not close terminal!)")
    Q_hw = pqc_ibm.transform(Z_eval)
    y_pred_hw = classifier.predict(Q_hw)
    acc_hw = accuracy_score(y_eval, y_pred_hw)
    
    print(f"Real Hardware Accuracy (200 samples): {acc_hw * 100:.2f}%")
    

    drop = acc_sim - acc_hw
    print("\n" + "="*50)
    print(" HARDWARE VALIDATION RESULTS")
    print("="*50)
    print(f" Simulator Accuracy: {acc_sim * 100:.2f}%")
    print(f" IBM Hardware Accuracy: {acc_hw * 100:.2f}%")
    print(f" Accuracy Drop: {drop * 100:.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()