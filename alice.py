"""
alice.py (quantum-enhanced FHE, CSV-based, processes ALL transactions)
Acts as Alice: 
- Loads a CSV of transactions
- Standardizes each transaction using the trained scaler
- Encrypts each standardized feature vector z 
- Calls Carol's encrypted polynomial surrogate
- Decrypts fraud score f_hat
- Maps f_hat to a fraud probability (gamma-shaped for interpretability)
- Uses surrogate coefficients to compute per-feature contributions
- Prints calibrated fraud probabilities + feature-based reasoning
- Writes CSV with predictions and resons for each transaction
"""
import math
import json
import numpy as np
import pandas as pd
import tenseal as ts
from pathlib import Path
import pickle
from carol_function import utils
from carol_function.carol_listener import compute_encrypted_score

ALICE_TXN_CSV = "alice_data.csv"

FEATURE_ORDER = [
    "amount_usd",
    "time_since_last_transaction_sec",
    "merchant_category",
    "location_distance_mi"
]

ARTIFACT_DIR = Path("quantum_training") / "artifacts"

# Mode-specific artifact config
PIPELINE_CONFIG = {
    "quantum": {
        "scaler_path": ARTIFACT_DIR / "scaler.pkl",
        "poly_model_path": ARTIFACT_DIR / "polynomial_model.json",
        "pred_path": ARTIFACT_DIR / "alice_preds_quantum.csv",
        "label": "QUANTUM VQC"
    },
    "classical": {
        "scaler_path": ARTIFACT_DIR / "scaler_nn.pkl",
        "poly_model_path": ARTIFACT_DIR / "polynomial_model_nn.json",
        "pred_path": ARTIFACT_DIR / "alice_preds_classical.csv",
        "label": "CLASSICAL NN"
    }
}

## Load quadratic surrogate model
def load_poly_model(path: Path):
    with open(path, "r") as f:
        model = json.load(f)

    # Gather terms
    a0 = float(model["bias"])
    a = np.array(model["linear"], dtype=float) # shape (4,)
    Q = np.array(model["quadratic"], dtype=float) # shape (4,4)

    return a0, a, Q

## Per-feature contributions from surrogate
def compute_feature_contributions(z, a0, a, Q):
    """
    Compute per-feature contributions C_i for the quadratic surrogate:
        f_hat(z) = a0 + az + z^T Q z
    Attribute:
        C_i = a_i z_i + z_i * (Q z)_i
    so that:
        sum_i C_i = (az) + z^T Q z = f_hat(z) - a0
    
    Negative contrib -> pushes toward fraud (higher p_fraud since p=(1-f)/2)
    Positive contrib -> pushes toward non-fraud
    """
    z = np.asarray(z, dtype=float)
    Qz = Q @ z      # shape(4,)
    contrib = (a * z) + (z * Qz)
    return contrib  # shape(4,)

## Natural language explanation from contrib
def explain_fraud_with_contribs(x, z, p_fraud, contrib):
    """
    Explanation based on:
    - raw features x
    - standardized features z
    - fraud probability p_fraud
    - per-feature contributions contrib (length 4)
    
    Convention:
    - Negative contrib -> Pushes toward fraud (higher p_fraud)
    - Positive contrib -> Pushed toward non-fraud

    Returns:
    - base (str): "Fraud unlikely" / "Fraud possible" / "Fraud likely"
    - reasons (list[str]): list of short textual reasons
    """
    amount, dt, cat, dist = x

    # Map feature indixes to human-readable labels
    feat_names = [
        "transaction amount",
        "time since last transaction",
        "merchant category",
        "location distance"
    ]

    contrib = np.array(contrib, dtype=float)

    # Base qualitative statement from probability
    if p_fraud < 0.48:
        base = "Fraud unlikely"
    elif p_fraud < 0.53:
        base = "Fraud possible"
    else:
        base = "Fraud likely"

    # Rank features by how much they push toward FRAUD:
    # negative contribution -> more fraud
    idx_sorted = np.argsort(contrib) # ascending; most negative

    reasons = []

    # Pick up to top 2 features pushing toward fraud or toward legit
    if p_fraud >= 0.5:
        # Higher fraud probability: look at most negative contributions
        top_idxs = idx_sorted[:2]
        for i in top_idxs:
            name = feat_names[i]
            if i == 0: # amount
                if amount > 500:
                    reasons.append(f"large {amount}")
                else:
                    reasons.append(f"{name} is unusual")
            elif i == 1: # time since last txn
                if dt < 300:
                    reasons.append(f"very short {name}")
                else:
                    reasons.append(f"{name} deviates from typical behavior")
            elif i == 2: # category
                if cat in [5, 6, 7]:
                    reasons.append(f"higher-risk {name}")
                else:
                    reasons.append(f"{name} is anomalous for this pattern")
            elif i == 3: # distance
                if dist > 50:
                    reasons.append(f"unusual {name}")
                else:
                    reasons.append(f"{name} deviates from usual locations")
    else: 
        # Lower fraud probability: look at most positive contributions
        top_idxs = idx_sorted[::-1][:2]
        for i in top_idxs:
            name = feat_names[i]
            if i == 0: # amount
                if amount <= 500:
                    reasons.append(f"moderate {name}")
                else:
                    reasons.append(f"{name} still within expected range")
            elif i == 1: # time since last txn
                if dt >= 300:
                    reasons.append("normal spacing between transactions")
                else:
                    reasons.append(f"{name} not strongly anomalous")
            elif i == 2: # category
                if cat in [5, 6, 7]:
                    reasons.append(f"low-risk {name}")
                else:
                    reasons.append(f"{name} consistent with past behavior")
            elif i == 3: # distance
                if dist > 50:
                    reasons.append("location close to usual area")
                else:
                    reasons.append(f"{name} not strongly suspicious")

    return base, reasons

def code_from_base_label(base_label: str):
    """
    Map qualitative label to numeric code:
    - Fraud unlikely -> 0
    - Fraud possible -> '-'
    - Fraud likley -> 1
    """
    if base_label == "Fraud unlikely":
        return 0
    if base_label == "Fraud likely":
        return 1
    return "-" # Fraud possible

## Alice main entrypoint
def main(mode:str = "quantum"):
    """
    Run Alice's encrypted pipeline.
    Mode:
        - "quantum"   -> use VQC artifacts (scaler.pkl, polynomial_model.json)
        - "classical" -> use NN artifacts (scaler_nn.pkl, polynomial_model_nn.json)
    """
    if mode not in PIPELINE_CONFIG:
        raise ValueError(f"[ALICE] Unknown mode '{mode}'. Use 'quantum' or 'classical'.")
    
    cfg = PIPELINE_CONFIG[mode]
    SCALER_PATH = cfg["scaler_path"]
    POLY_MODEL_PATH = cfg["poly_model_path"]
    PREDICTIONS_PATH = cfg["pred_path"]
    label = cfg["label"]

    print(f"[ALICE-{label}] Starting encrypted inference in '{mode}' mode.")

    # Load Alice's transaction history
    df = pd.read_csv(ALICE_TXN_CSV)
    for col in FEATURE_ORDER:
        if col not in df.columns:
            raise ValueError(f"[ALICE-{label}] Missing required column '{col}' in {ALICE_TXN_CSV}")
        
    print(f"[ALICE-{label}] Loaded {len(df)} transactions.")

    # Load scaler
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"[ALICE-{label}] {SCALER_PATH} not found. Run {mode}_training.train_{mode}_pipeline first."
        )
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Load polynomial surrogate coefficients for explanations
    if not POLY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"[ALICE-{label}] {POLY_MODEL_PATH} not found. Run surrogate training first."
        )
    a0, a, Q = load_poly_model(POLY_MODEL_PATH)

    # Create CKKS encryption context with secret key (only Alice has this)
    context = ts.context(
        ts.SCHEME_TYPE.CKKS, # use CKKS since it uses real numbers for calculations
        poly_modulus_degree=16384,
        # Use deeper modulus chain for degree-2 poly w/ ct-ct multiplies
        coeff_mod_bit_sizes=[60, 40, 40, 40, 60] # =240 bits (too large for degree 8192)
    )
    # Keys for rotations and multiplication (relinearization)
    context.generate_galois_keys()
    context.generate_relin_keys()
    context.global_scale = 2 ** 20 # base scale for pipeline

    # Save secret key + public context
    utils.write_data("secret_key.bin", context.serialize(save_secret_key=True)) # secret key for Alice
    public_ctx_proto = context.serialize() # public context for Carol
    if public_ctx_proto is None:
        raise RuntimeError("[ALICE-{label}] context.serialize() returned None; TenSEAL not initialized correctly.")
    
    results = [] # collect per-transaction outputs for CSV

    # Process each transaction
    print(f"[ALICE-{label}] Performing inferences on all {len(df)} transactions...")
    for idx, row in df.iterrows():
        txn_id = row.get("transaction_id", idx + 1)
        true_label = int(row["label"])

        x = np.array(
            [
                row["amount_usd"],
                row["time_since_last_transaction_sec"],
                row["merchant_category"],
                row["location_distance_mi"]
            ],
            dtype=np.float32
        )
        # print(f"\n[ALICE-{label}] Transaction {txn_id}: x = {x}")

        # Standardize
        x_2d = x.reshape(1, -1)
        z = scaler.transform(x_2d)[0].astype(np.float32)
        # print(f"[ALICE-{label}] Standardized z = {z}")

        # Encrypt z
        enc_txn = ts.ckks_vector(context, z)
        enc_txn_proto = enc_txn.serialize()

        # Call Carol locally (FHE surrogate evaluation)
        enc_score_proto = compute_encrypted_score(
            mode=mode,
            enc_txn_proto=enc_txn_proto,
            public_ctx_proto=public_ctx_proto
        )

        # Decrypt score
        enc_score = ts.lazy_ckks_vector_from(enc_score_proto)
        enc_score.link_context(context)
        f_hat = float(enc_score.decrypt()[0]) # decrypted expectation value
        # print(f"[ALICE-{label}] Decrypted model score f_hat = {f_hat:.4f}")

        # # Canonical model-consistent probability
        # # -> Mapping used during training (BCE with p=(1-f)/2)
        # p_model = (1.0 - f_hat) / 2.0
        # p_model = float(max(0.0, min(1.0, p_model))) # clip for safety

        # Gamma-based "risk" probability calibration for interpretability:
        # -> VQC f_hat mapping to p produced probabilities clustered near 0.5 #    (small dataset)
        # -> Introducing a gamma factor that depends on z here to spread
        #    probabilities for better interpretabilitiy
        gamma = sum(z)  # heuristic sharpness factor
        logit = -gamma * f_hat

        # Map logit to pseduo-probability in [0,1]
        # (Display/interpretability mapping only)
        p_fraud = (1.0 - logit) / 2.0
        p_fraud = float(max(0.0, min(1.0, p_fraud))) # clip for safety
       
        risk = int(round(p_fraud * 100))

        # print(f"[ALICE-{label}] Fraud probability = {p_fraud:.2f} -> Risk score = {risk}")

        # Compute per-feature contributions using surrogate coefficients (on plaintext z)
        contribs = compute_feature_contributions(z, a0, a, Q)
        # print(f"[ALICE-{label}] Feature contributions (approx): {contribs}")

        # Explanation using both raw features and contributions
        base_label, reasons = explain_fraud_with_contribs(x, z, p_fraud, contribs)
        reasons_text = "+".join(reasons) if reasons else "no strong anomalous pattern detected from basic features"
        # print(f"[ALICE-{label}] Reasoning:\n  {base_label}:\n\t" + " +\n\t".join(reasons) if reasons else f"    {base_label}: {reasons_text}")

        pred_code = code_from_base_label(base_label)

        # Collect for CSV
        results.append(
            {
                "transaction_id": txn_id,
                "true_label": true_label,
                "f_hat": f_hat,
                "p_fraud": p_fraud,
                "risk_score": risk,
                "base_label": base_label,
                "pred_code": pred_code,
                "reasons": reasons_text
            }
        )

    ## Save user-reasable prediction to CSV
    pred_df = pd.DataFrame(results)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"[ALICE-{label}] Saved prediction to {PREDICTIONS_PATH}")

    if __name__ == "__main__":
        main()