"""
carol_function/carol_listener.py
Acts as Carol: 
- Evaluates dense quadratic surrogate under CKKS encryption:
    f_hat(z) = bias + sum_i(linear[i] z_i) + sum_{i<=j}(quadratic[i,j] z_i z_j)
- Returns encrypted scalar fraud score (compatible with Alice's decryption and mapping)
"""
import json
from pathlib import Path
import tenseal as ts
from . import utils

# Paths to artifacts exported by quantum training pipeline
ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "quantum_training" / "artifacts"

N_FEATURES = 4 # [amount, time_since_last, category, distance]

## Load dense quadratic surrogate
def load_poly_model(mode:str = "quantum"):
    if mode == "quantum":
        POLY_MODEL_PATH = ARTIFACT_DIR / "polynomial_model.json"
    elif mode == "classical":
        POLY_MODEL_PATH = ARTIFACT_DIR / "polynomial_model_nn.json"

    with open(POLY_MODEL_PATH, "r") as f:
        return json.load(f)

## Extract encrypted scalars
def extract_scalar_features(enc_txn: ts.CKKSVector, d: int):
    """
    Given enc_txn with z0..z_{d-1} in its first d slots,
    return [ENC(z0), ..., Enc(zd-1)] as scalar CKKSVectors
    """
    enc_scalars = []
    for i in range(d):
        mask = [0.0] * d
        mask[i] = 1.0
        masked = enc_txn * mask     # plaintext masking
        zi_enc = masked.sum()       # slot-sum -> scalar encrypted
        enc_scalars.append(zi_enc)
    return enc_scalars

## Evaluate encrypted quadratic polynomial
def encrypted_polynomial_score(mode:str, context: ts.Context, enc_txn: ts.CKKSVector) -> ts.CKKSVector:
    """
    Compute encrypted f_hat(z) = bias 
                                + sum_i(a_i z_i) 
                                + sum_{i<=j}(a_{ij} z_i z_j)
    - enc_txn: CKKSVector holding standardized z features in first N_FEATURES slots
    - Returns CKKSVector of length 1 (encrypted scalar score)
    """
    model = load_poly_model(mode)
    bias = float(model["bias"])
    linear = model["linear"]
    quadratic = model["quadratic"] # 4x4

    d = 4
    enc_z = extract_scalar_features(enc_txn, d)
    # Initialize encrypted score as encrypted bias
    enc_score = ts.ckks_vector(context, [bias])

    ## STEP 1: Linear terms -> sum_i(linear[i] z_i)
    for i in range(d):
        coef = float(linear[i])
        if abs(coef) < 1e-12:
            continue
        enc_score += enc_z[i] * coef

    ## STEP 2: Quadratic terms (diag) -> z_i^2 * q_ii
    for i in range(d):
        coef = float(quadratic[i][i])
        if abs(coef) < 1e-12:
            continue
        enc_score += (enc_z[i] * enc_z[i]) * coef

    ## STEP 3: Off-diagonal terms -> z_i z_j * q_ij, i<j
    for i in range(d):
        for j in range(i + 1, d): # only i<j
            coef = float(quadratic[i][j])
            if abs(coef) < 1e-12:
                continue
            enc_score += (enc_z[i] * enc_z[j]) * coef
            # enc_score += 2 * (enc_z[i] * enc_z[j]) * coef


    return enc_score

## Public-facing API Carol exposes to Alice
def compute_encrypted_score(mode:str, enc_txn_proto: bytes, public_ctx_proto: bytes) -> bytes:
    """
    Rebuild public CKKS context and encrypted input vector.
    Compute encrypted score.
    Return serialized encrypted result.
    """
    context = ts.context_from(public_ctx_proto)
    enc_txn = ts.ckks_vector_from(context, enc_txn_proto)
    enc_score = encrypted_polynomial_score(mode, context, enc_txn)
    return enc_score.serialize()