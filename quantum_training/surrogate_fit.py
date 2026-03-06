"""
quantum_training/surrogate_fit.py
Fits explicit degree-2 polynomial surrogate.
Performed manually to avoid indexing/parsing issues.
"""
import numpy as np
from sklearn.metrics import r2_score
from .utils_io import save_json, ARTIFACT_DIR

FEATURE_NAMES = ["x0", "x1", "x2", "x3"] # z=[amount, time, category, distance]
RIDGE_L2 = 0.0 # try no regularization

def build_design_matrix(Z: np.ndarray):
    """
    Build a full degree-2 polynomial design matrix by hand.
    Columns: [1,
              z0, z1, z2, z3,
              z0^2, z1^2, z2^2, z3^2,
              z0 z1, z0 z2, z0 z3, z1 z2, z1 z3, z2 z3]
    """
    N, d = Z.shape
    assert d == 4, f"Expected 4 features, got {d}"

    X_rows = []
    for n in range(N):
        z = Z[n, :] # shape(4,)
        z0, z1, z2, z3 = z

        row = [1.0, # bias
               z0, z1, z2, z3,
               z0**2, z1**2, z2**2, z3**2,
               z0*z1, z0*z2, z0*z3, z1*z2, z1*z3, z2*z3]
        X_rows.append(row)

    X = np.array(X_rows, dtype=float) # shape(N, 15)
    return X

def main(mode:str = "quantum"):
    PIPELINE_CONFIG = {
        "quantum": {
            "output_path": ARTIFACT_DIR / "vqc_outputs.npz",
            "poly_model_path": ARTIFACT_DIR / "polynomial_model.json",
            "surr_metrics_path": ARTIFACT_DIR / "surrogate_metrics.json"
        },
        "classical": {
            "output_path": ARTIFACT_DIR / "nn_outputs.npz",
            "poly_model_path": ARTIFACT_DIR / "polynomial_model_nn.json",
            "surr_metrics_path": ARTIFACT_DIR / "surrogate_metrics_nn.json"

        }
    }
    cfg = PIPELINE_CONFIG[mode]
    output_path = cfg["output_path"]
    poly_model_path = cfg["poly_model_path"]
    surr_metrics_path = cfg["surr_metrics_path"]

    ## Load VQC outputs
    data = np.load(ARTIFACT_DIR / output_path)
    Z = data["Z"] # standardized features, shape(N, 4)
    f = data["f"] # VQC outputs, shape(N,)

    N, d = Z.shape
    if d != 4:
        raise ValueError(f"[Surrogate] Expected 4 features in Z, got {d}")
    
    print(f"[Surrogate] Fitting polynomial on {N} samples.")

    ## Build design matrix
    X = build_design_matrix(Z) # shape(N, 15)
    
    ## Small L2 (ridge) regularization via closed form:
    ## (X^T X + lambdaI)^{-1} X^T f
    ## keep lambda = 0 for now (pure least squares)
    if RIDGE_L2 == 0.0:
        beta, *_ = np.linalg.lstsq(X, f, rcond=None) # beta, shape(15,N)
    else: 
        XtX = X.T @ X
        XtX_reg = XtX + RIDGE_L2 * np.eye(XtX.shape[0])
        Xtf = X.T @ f
        beta = np.linalg.solve(XtX_reg, Xtf)

    ## Map beta to bias, linear, quadratic
    # beta index layout:
    # 0: bias
    # 1-4: z0..z3       (linear)
    # 5-8: z0^2..z3^2   (diagonal quadratic)
    # 9:    z0 z1
    # 10:   z0 z2
    # 11:   z0 z3
    # 12:   z1 z2
    # 13:   z1 z3
    # 14:   z2 z3
    bias = float(beta[0])
    linear = np.zeros(4, dtype=float)
    quadratic = np.zeros((4,4), dtype=float)

    # Linear terms
    linear[:] = beta[1:5]

    # Diagonal quadratic terms
    quadratic[0,0] = beta[5]
    quadratic[1,1] = beta[6]
    quadratic[2,2] = beta[7]
    quadratic[3,3] = beta[8]

    # Off-diagonal (symmetric) interactions
    quadratic[0,1] = quadratic[1,0] = beta[9]
    quadratic[0,2] = quadratic[2,0] = beta[10]
    quadratic[0,3] = quadratic[3,0] = beta[11]
    quadratic[1,2] = quadratic[2,1] = beta[12]
    quadratic[1,3] = quadratic[3,1] = beta[13]
    quadratic[2,3] = quadratic[3,2] = beta[14]

    ## Evaluate surrogate on training data for sanity check
    def poly_predict(Z_input):
        # Ensure Z_input is 2D array with shape(N, 4)
        Z_arr = np.asarray(Z_input, dtype=float)

        # If a single sample is passed as a 1D vector, reshape to (1, 4)
        if Z_arr.ndim == 1:
            if Z_arr.size != 4:
                raise ValueError(f"[Surrogate] Expected a 4-element vector, got {Z_arr.size} elements.")
            Z_arr = Z_arr.reshape(1, 4)
        
        # Now, expect (N, 4)
        if Z_arr.shape[1] != 4:
            raise ValueError(f"[Surrogate] Expected 4 features per row, got {Z_arr.shape[1]}")

        preds = []
        for z0, z1, z2, z3 in Z_arr:
            # Manual polynomial: f = b + 1z + z^T Q z
            total = bias
            z_vec = np.array([z0, z1, z2, z3])
            total += np.dot(linear, z_vec)

            # Diagonal terms: q_ii * z_i z_i
            total += (
                z0**2 * quadratic[0,0]
                + z1**2 * quadratic[1,1]
                + z2**2 * quadratic[2,2]
                + z3**2 * quadratic[3,3]
            )

            # Cross terms: 2 * q_ij * z_i z_j
            total += 2 * (
                z0*z1*quadratic[0,1] +
                z0*z2*quadratic[0,2] +
                z0*z3*quadratic[0,3] +
                z1*z2*quadratic[1,2] +
                z1*z3*quadratic[1,3] +
                z2*z3*quadratic[2,3]
            )

            preds.append(total)
        return np.array(preds, dtype=float)
    
    ## Prediction and metrics
    f_hat = poly_predict(Z)
    r2 = r2_score(f, f_hat)
    corr = np.corrcoef(f, f_hat)[0,1] # correlation

    print("[Surrogate] f_range:", float(f.min()), float(f.max()))
    print("[Surrogate] f_hat range:", float(f_hat.min()), float(f_hat.max()))
    print("[Surrogate] bias:", bias)
    print("[Surrogate] linear:", linear)
    print("[Surrogate] quadratic diag:", np.diag(quadratic))

    ## Save model
    model_json = {
        "degree": 2,
        "bias": bias,
        "linear": linear.tolist(),
        "quadratic": quadratic.tolist(),
        "term_convention": "Explicit degree-2 polynomial on z=[x0,x1,x2,x3]",
        "feature_indexing": {
            "x0": "amount_usd", 
            "x1": "time_since_last_txn_sec",
            "x2": "merchant_category",
            "x3": "location_distance_mi"
        }
    }
    save_json(model_json, poly_model_path)

    metrics = {
        "ridge_alpha": RIDGE_L2,
        "r2": float(r2),
        "pearson_r": float(corr),
        "n_features_poly": int(len(beta))
    }
    save_json(metrics, surr_metrics_path)

    print(f"[Surrogate] Saved {poly_model_path} & {surr_metrics_path}")
    print(f"[Surrogate] R^2={r2:.2f}, corr={corr:.2f}")

if __name__ == "__main__":
    main()