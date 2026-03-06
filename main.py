"""
main.py
Entry point for quantum + FHE fraud detection system

Behavior:
- Run both pipelines:
    1) Quantum VQC + polynomial surrogate
    2) Classical MLP + polynomial surrogate

For each model:
- If model-specific predicition CSV does NOT exist:
    + Train model + surrogate
    + Then, run Alice's encrypted inference pipeline
    + Save predictions to:
        alice_preds_quantum.csv     (for VQC)
        alice_preds_classical.csv   (for MLP)
- If prediciton CSV already exists:
    + Skip training/inference and only evaluate CSV
Then
- Print detailed metrics for each model
- Print a short comparison of quantum vs classical accuracy
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from quantum_training.train_quantum_pipeline import main as train_quantum_pipeline
from quantum_training.train_classical_pipeline import main as train_classical_pipeline
from quantum_training.utils_io import ARTIFACT_DIR, load_json, load_pickle
from alice import main as alice_main

# Temporary predictions path used by alice.py
PRED_TMP_PATH = ARTIFACT_DIR / "alice_predictions.csv"

# Model-specific prediction CSVs
PRED_QUANTUM_PATH = ARTIFACT_DIR / "alice_preds_quantum.csv" 
PRED_CLASSICAL_PATH = ARTIFACT_DIR / "alice_preds_classical.csv" 

def artifacts_exist() -> bool:
    """
    Check if key artifacts from training already exist.
    """
    scaler_path = ARTIFACT_DIR / "scaler.pkl"
    poly_path = ARTIFACT_DIR / "polynomial_model.json"
    return scaler_path.exists() and poly_path.exists()

def evaluate_predictions(pred_path: Path, model_label: str, runtime: float | None):
    """
    Evaluate predictions CSV for given model
    - pred_path: path to alice_pres_*.csv
    - model_label: string used in logs, e.g. "QUANTUM" or "CLASSICAL"
    - runtime: runtme for Alice pipeline
    """
    df = pd.read_csv(pred_path)

    # Ensure required column exist
    required_cols = {"transaction_id", "true_label", "pred_code", "p_fraud", "base_label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"[EVAL-{model_label}] Missing required columns in predictions CSV: {missing}")
    
    # Convert pred_code to numeric 0/1 where possible (0 or 1), NaN for "-" (Fraud possible)
    def to_int_or_nan(x):
        try:
            return int(x)
        except Exception:
            return np.nan
        
    df["pred_numeric"] = df["pred_code"].apply(to_int_or_nan)
    mask_confident = ~df["pred_numeric"].isna()

    n_total = len(df)
    n_confident = int(mask_confident.sum())

    ## Accuracy 1: Confident only
    if n_confident > 0:
        y_true_conf = df.loc[mask_confident, "true_label"].astype(int).values
        y_pred_conf = df.loc[mask_confident, "pred_numeric"].astype(int).values
        accuracy_confident = float((y_true_conf == y_pred_conf).mean())

        tf_conf = int(((y_true_conf == 1) & (y_pred_conf == 1)).sum())
        tl_conf = int(((y_true_conf == 0) & (y_pred_conf == 0)).sum())
        ff_conf = int(((y_true_conf == 0) & (y_pred_conf == 1)).sum())
        fl_conf = int(((y_true_conf == 1) & (y_pred_conf == 0)).sum())
    else:
        accuracy_confident = float("nan")
        tf_conf, tl_conf, ff_conf, fl_conf = 0
    
    ## Accuracy 2: Treat "Fraud possible" (NaN) as fraud (1)
    df["pred_possible_as_fraud"] = df["pred_numeric"].copy()
    df["pred_possible_as_fraud"] = df["pred_possible_as_fraud"].fillna(1)

    y_true_all = df["true_label"].astype(int).values
    y_pred_all = df["pred_possible_as_fraud"].astype(int).values

    accuracy_possible_as_fraud = float((y_true_all == y_pred_all).mean())

    # Confusion matric for all predictions (possible -> 1)
    tf_all = int(((y_true_all == 1) & (y_pred_all == 1)).sum())
    tl_all = int(((y_true_all == 0) & (y_pred_all == 0)).sum())
    ff_all = int(((y_true_all == 0) & (y_pred_all == 1)).sum())
    fl_all = int(((y_true_all == 1) & (y_pred_all == 0)).sum())

    ## Print results
    print(f"\n[EVAL-{model_label}] Benchmark results on Alice predictions")
    print(f"    Total transactions:             {n_total}")
    print(f"    Transactions with hard label:   {n_confident}")
    print(f"    Runtime (Alice pipeline):       {runtime:.2f} seconds")

    print(f"\n    Accuracy (confident only):      {accuracy_confident:.2f}")
    print(f"    Confusion matrix (confident only):")
    print(f"        TF (true fraud predicted fraud):       {tf_conf}")
    print(f"        TL (true legit predicted legit):       {tl_conf}")
    print(f"        FF (true legit predicted fraud):       {ff_conf}")
    print(f"        FL (true fraud predicted legit):       {fl_conf}")
    
    print(f"\n    Accuracy (possible -> fraud=1): {accuracy_possible_as_fraud:.2f}")
    print(f"    Confusion matrix (possible -> fraud=1):")
    print(f"        TF (true fraud predicted fraud):       {tf_all}")
    print(f"        TL (true legit predicted legit):       {tl_all}")
    print(f"        FF (true legit predicted fraud):       {ff_all}")
    print(f"        FL (true fraud predicted legit):       {fl_all}")

    return {
        "accuracy_confident": accuracy_confident,
        "accuracy_possible_as_fraud": accuracy_possible_as_fraud,
        "runtime": runtime
    }

def run_pipeline(mode: str, model_label: str, train_fn, pred_out_path: Path):
    """
    Run a pipeline (quantum or classical)
    - model_label: string used in logs, e.g. "QUANTUM" or "CLASSICAL"
    - train_fn: function that trains model + surrogate
    - pred_out_path: where to store model-specific predictions CSV
    """
    print(f"\n[MAIN-{model_label}] Starting pipeline...")

    # Check if training artifacts exist
    artifacts_ready = artifacts_exist() if model_label == "QUANTUM VQC" else pred_out_path.exists()

    # Train if needec
    if not artifacts_ready:
        print(f"[MAIN-{model_label}] No predictions found.")
        print(f"[MAIN-{model_label}] Running training pipeline...")
        train_fn()
        print(f"[MAIN-{model_label}] Training complete.\nRunning Alice's encrypted pipeline...")
    else:
        print(f"[MAIN-{model_label}] Found existing predictions at {pred_out_path}")
        print(f"[MAIN-{model_label}] Skipping training/inference; evaluating existing CSV.")

    # Run Alice's pipeline
    print(f"[MAIN-{model_label}] Running Alice's encrypted inference pipeline...")

    start = time.time()
    alice_main(mode)
    runtime = time.time() - start

    # # Load predictions
    # if not PRED_TMP_PATH.exists():
    #     raise FileNotFoundError(
    #         f"[MAIN-{model_label}] Predictions file not found at {PRED_TMP_PATH}."
    #         "Make sure alice.py ran successfully."
    #     )
    
    # Copy/rename to model-specific CSV
    # df_tmp = pd.read_csv(pred_out_path)
    # ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    # df_tmp.to_csv(pred_out_path, index=False)
    # print(f"[MAIN-{model_label}] Saved predictions to {pred_out_path}")

    # Evaluate predictions from the model-specific CSV
    metrics = evaluate_predictions(pred_out_path, model_label, runtime)
    return metrics

def compare_probability_profiles():
    """
    Compare quantum vs classical probability profiles on the same transactions.
    Prints:
    - number of overlapping transaction_ids
    - mean / max / std of |p_fraud_quantum - p_fraud_classical|
    - correlation between the two probability vectors
    """
    if not PRED_QUANTUM_PATH.exists() or not PRED_CLASSICAL_PATH.exists():
        print("[COMPARE] One or both prediction CSVs missing; skipping probability comparison.")
        return
    
    df_q = pd.read_csv(PRED_QUANTUM_PATH)
    df_c = pd.read_csv(PRED_CLASSICAL_PATH)

    # Be explicit about the columns we need
    cols_needed = {"transaction_id", "p_fraud"}
    if not cols_needed.issubset(df_q.columns):
        print("[COMPARE] Quantum predictions missing required columns; skipping probability comparison.")
        return
    if not cols_needed.issubset(df_c.columns):
        print("[COMPARE] Classical predictions missing required columns; skipping probability comparison.")
        return

    merged = pd.merge(
        df_q[["transaction_id", "p_fraud"]],
        df_c[["transaction_id", "p_fraud"]],
        on="transaction_id",
        suffixes=("_quantum", "_classical")
    )

    if merged.empty:
        print("[COMPARE] No overlapping transaction_ids between quantum and classical CSVs.")
        return

    diffs = np.abs(merged["p_fraud_quantum"] - merged["p_fraud_classical"])
    mean_diff = diffs.mean()
    max_diff = diffs.max()
    std_diff = diffs.std()

    # Correlation (if there is variation)
    if merged["p_fraud_quantum"].nunique() > 1 and merged["p_fraud_classical"].nunique() > 1:
        corr = merged["p_fraud_quantum"].corr(merged["p_fraud_classical"])
    else:
        corr = float("nan")

    print("\n[COMPARE] Probability profile difference (Quantum VQC vs Classical MLP)")
    print(f"    Overlapping transactions:              {len(merged)}")
    print(f"    Mean |p_q - p_c|:                      {mean_diff:.4f}")
    print(f"    Max  |p_q - p_c|:                      {max_diff:.4f}")
    print(f"    Std  |p_q - p_c|:                      {std_diff:.4f}")
    print(f"    Corr(p_q, p_c):                        {corr:.4f}")

def main():
    print(f"[MAIN] Quantum + FHE Fraud Detection System")

    # 1) Quantum VQC pipeline
    quant_metrics = run_pipeline(
        mode = "quantum",
        model_label="QUANTUM VQC",
        train_fn=train_quantum_pipeline,
        pred_out_path=PRED_QUANTUM_PATH
    )

    # 2) Classical MLP pipeline
    class_metrics = run_pipeline(
        mode = "classical",
        model_label="CLASSICAL MLP",
        train_fn=train_classical_pipeline,
        pred_out_path=PRED_CLASSICAL_PATH
    )

    # 3) Side-by-side comparison
    print(f"\n[COMPARE] Quantum VQC vs. Classical MLP")
    print(
        f"    Accuracy (Confident-Only):"
        f"  Quantum = {quant_metrics['accuracy_confident']:.3f},"
        f"  Classical = {class_metrics['accuracy_confident']:.3f}"
    )
    print(
        f"    Accuracy (Possible -> Fraud=1):"
        f"  Quantum = {quant_metrics['accuracy_possible_as_fraud']:.3f},"
        f"  Classical = {class_metrics['accuracy_possible_as_fraud']:.3f}"
    )
    print(
        f"    Runtime:"
        f"  Quantum = {quant_metrics['runtime']:.2f}s,"
        f"  Classical = {class_metrics['runtime']:.2f}s"
    )

    # # After both quant_metrics and class_metrics have been computed / printed:
    # compare_probability_profiles()


    print(f"\n[MAIN] Done.")

if __name__ == "__main__":
    main()