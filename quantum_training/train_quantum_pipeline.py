""" 
quantum_training/train_quantum_pipeline.py
Conveniently runs VQC training and surrogate fit.
"""
from . import vqc_train
from . import surrogate_fit

def main():
    print("[Pipeline] Training quantum VQC...")
    vqc_train.main()
    print("[Pipeline] Fitting polynomial surrogate...")
    surrogate_fit.main()
    print("[Quantum Pipeline] Quantum pipeline done.\n")

if __name__ == "__main__":
    main()