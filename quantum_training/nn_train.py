"""
quantum_training/nn_train.py
Train a classical neural network (MLP) on alice_data.csv
Outputs:
- scaler.pkl and feature_spec.json (same format as quantum pipeline)
- vqc_outputs.npz containing:
    Z: standaradized features (N, 4)
    f: continuous scores in [-1, 1] derived from MLP fraud probabilities
    y: true labels
These are then used by surrogate_fit.py to fit a degree-2 polynomial surrogate
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from .utils_io import ARTIFACT_DIR, save_json, save_pickle

DATA_CSV = Path("alice_data.csv")

FEATURES = [
    "amount_usd",
    "time_since_last_transaction_sec",
    "merchant_category",
    "location_distance_mi"
]
LABEL = "label"

SEED = 7

def main():
    ## 1) Load data
    df = pd.read_csv(DATA_CSV)
    X = df[FEATURES].values.astype(float)
    y = df[LABEL].values.astype(int) # 0 = legit, 1 = fraud

    print("[NN] Label distribution:", np.bincount(y))

    ## 2) Train/test split (for simple classical benchmark stats)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    ## 3) Standardize features (same idea as VQC pipeline
    scaler = StandardScaler()
    Z_train = scaler.fit_transform(X_train).astype(float)
    Z_test = scaler.transform(X_test).astype(float) # standardized features

    # Save scalar + feature specifications for Alice & Carol
    feature_spec = {
        "feature_order": FEATURES,
        "scaling": {
            "type": "standard",
            "means": scaler.mean_.tolist(),
            "stds": scaler.scale_.tolist()
        }
    }
    save_json(feature_spec, "feature_spec_nn.json")
    save_pickle(scaler, "scaler_nn.pkl")
    
    ## 4) Train a simple MLP classifier on standardized Z
    clf = MLPClassifier(
        hidden_layer_sizes=(8,8),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=SEED
    )
    clf.fit(Z_train, y_train)

    ## 5) Evaluate on held-out test set
    p_test = clf.predict_proba(Z_test)[:, 1]
    y_pred_test = (p_test >= 0.5).astype(int)
    auc = roc_auc_score(y_test, p_test)
    acc = accuracy_score(y_test, y_pred_test)
    print(f"[NN] Test AUROC: {auc:.2f} | Test accuracy: {acc:.2f}")

    ## 6) Generate scores for ALL data (for surrogate fitting)
    Z_all = scaler.transform(X).astype(float)   # shape (N, 4)
    p_all = clf.predict_proba(Z_all)[:, 1]      # fraud probability in [0, 1]

    # Map to f in [-1, 1], consistent with VQC interface:
    #   p_fraud = (1-f)/2 <-> f = 1-2p_fraud
    f_all = 1.0 - 2.0 * p_all

    # Save outputs for surrogate_fit
    np.savez(ARTIFACT_DIR / "nn_outputs.npz", Z=Z_all, f=f_all, y=y)
    print("[NN] Saved nn_outputs.npz for polynomial surrogate fitting")

if __name__ == "__main__":
    main()