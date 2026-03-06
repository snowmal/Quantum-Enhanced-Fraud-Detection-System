"""
quantum_training/vqc_train.py
Trains a 2-layer, 4-qubit VQC with binary cross-entropy loss and analytic (adjoint) gradients.

Pipeline Summary:
- Load transaction data from alice_data.csv
- Standardize encrypted features using StandardScaler
- Clip standardized features to [-ANGLE_CLIP_K, +ANGLE_CLIP_K]
- Map clipped features z to rotation angles theta = ALPHA * Z for RY encoding
- Define a 4-qubit 2-layer VQC:
    + Data Encoding: RY(theta_i) on each qubit i
    + Variational Layers: RY+RZ per qubit, followed by a CNOT chain (entanglement)
    + Output: Expectation value of PauliZ on wire 0, f(x) in [-1,1]
- Interpret f(x) as a score and map to fruad probability via:
    p_fraud = (1 - f(x)) / 2
- Train using full-batch gradient descent to minimize binary cross-entropy:
    L = -mean( y log(p) + (1-y) log(1-p))
- Save artifacts for downstream surrogate and FHE pipeline:
    + feature_spec.json  (feature order + scaling params)
    + scaler.pkl         (fitted StandardScaler)
    + vqc_outputs.npz    (Z, f, y for surrogate fitting)
    + vqc_params.npz     (trained quantum weights + angle mapping params)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import pennylane as qml
from pennylane import numpy as pnp # autograd-enabled NumPy
from .utils_io import ARTIFACT_DIR, save_json, save_pickle

DATA_CSV = Path("alice_data.csv")

FEATURES = [
    "amount_usd",
    "time_since_last_transaction_sec",
    "merchant_category",
    "location_distance_mi"
]
LABEL = "label"

N_QUBITS = 4
N_LAYERS = 2

SEED = 7

## Standardization and angle mapping
ANGLE_CLIP_K = 3 # clip z to +/- K std devs before mapping to angles
ALPHA = (np.pi / 2.0) / ANGLE_CLIP_K # scales z_i to theta_i in [-pi/2, +pi/2]

EPOCHS = 80 # number of gradient descent step
LR = 0.05   # learning rate
np.random.seed(SEED)

def main():
    ## STEP 1: Load and preprocess data
    df = pd.read_csv(DATA_CSV)
    X = df[FEATURES].values.astype(float)
    y = df[LABEL].values.astype(int) # 0 = legit, 1 = fraud

    print("[VQC] Label distribution:", np.bincount(y))

    ## STEP 2: Standardize features and map to angles in [-pi/2, pi/2]
    scaler = StandardScaler()
    Z = scaler.fit_transform(X).astype(float) # standardized features

    # Clip before angle mapping to keep angles in [-pi/2, pi/2]
    Z_clipped = np.clip(Z, -ANGLE_CLIP_K, ANGLE_CLIP_K)
    Theta_data = ALPHA * Z_clipped # theta_i = ALPHA * z_i (angles for RY)

    # Save scalar + feature specifications for Alice & Carol
    feature_spec = {
        "feature_order": FEATURES,
        "scaling": {
            "type": "standard",
            "means": scaler.mean_.tolist(),
            "stds": scaler.scale_.tolist(),
            "clip_k": ANGLE_CLIP_K,
            "alpha": ALPHA
        }
    }
    save_json(feature_spec, "feature_spec.json")
    save_pickle(scaler, "scaler.pkl")

    # Convert training data to PennyLane's numpy (use all data, full-batch)
    pnp.random.seed(SEED)
    Th_all = pnp.array(Theta_data)
    y_all = pnp.array(y)
    n_all = len(y_all)

    ## STEP 3: Quantum model (VQC) with adjoint differentiation
    # Adjoint requires shots=None (analytic expectations)
    dev = qml.device("default.qubit", wires=N_QUBITS, shots=None)

    def entangle():
        # Simple CNOT chain: CNOT(0->1), CNOT(1->2), CNOT(2->3)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i,i+1])

    # Quantum parameters = N_LAYERS * N_QUBITS * 2 (RY+RZ per qubit per layer)
    N_Q_PARAMS = N_LAYERS * N_QUBITS * 2

    @qml.qnode(dev, interface="autograd", diff_method="adjoint")
    def qnode(theta_data, w_q):
        """
        Single-output VQC: 
        - Input: theta_data (4 angles), w_q (trainable params)
        - Output: expectation of PauliZ on wire 0, f(x) in [-1,1]
        """
        # Reshape quantum params: [layers, qubits, 2(params per qubit)]
        w_q_reshaped = w_q.reshape((N_LAYERS, N_QUBITS, 2))
        
        # Data encoding (angle encoding)
        for i in range(N_QUBITS):
            qml.RY(theta_data[i], wires=i)
        
        # Variational layers with entanglement
        for l in range(N_LAYERS):
            for i in range(N_QUBITS):
                qml.RY(w_q_reshaped[l,i,0], wires=i)
                qml.RZ(w_q_reshaped[l,i,1], wires=i)
            entangle()

        return qml.expval(qml.PauliZ(0)) # f(z;W) in [-1,1]

    def vqc(theta_data, w_q):
        """
        Wrapper around qnode: return f(x) in [-1, 1]
        f(x) later mapped to fraud probability via:
            p_fraud = (1 = f(x)) / 2
        """
        return qnode(theta_data, w_q)

    ## STEP 4: Initialize trainable params and optimizer
    w_q = 0.01 * pnp.random.randn(N_Q_PARAMS)
    opt = qml.GradientDescentOptimizer(stepsize=LR)

    def bce_loss(w_param):
        """
        Binary cross-entropy loss for the VQC:
        - y in {0,1} is the fraud label
        - f(x) in [-1,1] si the VQC score
        - f(x) mapped to fraud probability via:
            p_fraud= (1 - f(x)) / 2
          so that f=-1 -> p=1 (fraud), f=+1 -> p=0 (legit)
        - Loss:
            L = -mean( y log(p) + (1-y) log(1-p))
        """
        preds = []
        for i in range(n_all):
            preds.append(vqc(Th_all[i], w_param))
        preds = pnp.array(preds)    # f(x) in (-1, 1)
        p = (1.0 - preds) / 2.0     # map to [0,1], interpreted as fraud prob
        
        eps = 1e-6
        p = pnp.clip(p, eps, 1.0 - eps) # avoid log(0)

        return -pnp.mean(y_all * pnp.log(p) + (1 - y_all) * pnp.log(1-p))

    ## STEP 5: Full-batch training loop (small dataset)
    for epoch in range(EPOCHS):
        w_q = opt.step(bce_loss, w_q)
        cost = bce_loss(w_q)

        # Monitor AUROC on validation
        f_all = pnp.array([vqc(Th_all[i], w_q) for i in range(n_all)])
        f_all_np = np.array(f_all, dtype=float)
        # Convert to fraud probability: p_fraud = (1 - f)/2
        p_fraud = (1.0 - f_all_np) / 2.0

        try:
            auc = roc_auc_score(y, p_fraud)
        except ValueError:
            auc = float("nan")

        if epoch == 0 or (epoch + 1) % 20 == 0 :
            print(f"[VQC] Epoch {epoch+1:02d} | Cost = {float(cost):.4f} | AUROC: {auc:.3f}")

    # Final diagnostics
    f_all = pnp.array([vqc(Th_all[i], w_q) for i in range(n_all)])
    f_all = np.array(f_all, dtype=float)
    print("[VQC] f_all range:", float(f_all.min()), float(f_all.max()))

    ## STEP 6: Save outputs for surrogate and FHE
    np.savez(ARTIFACT_DIR / "vqc_outputs.npz", Z=Z, f=f_all, y=y)
    np.savez(
        ARTIFACT_DIR / "vqc_params.npz",
        w_q=np.array(w_q, dtype=float),
        alpha=ALPHA,
        clip_k=ANGLE_CLIP_K
    )
    print("[VQC] Saved scaler, feature_spec, vqc_outputs, vqc_params")


if __name__ == "__main__":
    main()