"""
quantum_training/train_classical_pipeline.py
Classical training pipeline:
1. Train MLPClassifier on alice_data.csv to get continuous scores f(z).
2. Fit degree-2 polynomial surrogate on (Z,f)
Artifacts:
- scaler.pkl, feature_spec.json
- vqc_outputs.npz (from nn_train)
- polynomial_model.json (from surrogate_fit)
"""
from . import nn_train
from . import surrogate_fit

def main():
    print("[Classical Pipeline] Training classical MLP...")
    nn_train.main()
    print("[Classical Pipeline] Fitting polynomial surrogate...")
    surrogate_fit.main("classical")
    print("[Classical Pipeline] Classical pipeline done.\n")

if __name__ == "__main__":
    main()