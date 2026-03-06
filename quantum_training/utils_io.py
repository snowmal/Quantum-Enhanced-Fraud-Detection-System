"""
quantum_training/utils_io.py
Assists with file loading/saving
"""
import json
import os
import pickle
from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

def save_json(obj, path):
    path = ARTIFACT_DIR / path if not os.path.isabs(path) else path
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)

def load_json(path):
    path = ARTIFACT_DIR / path if not os.path.isabs(path) else path
    with open(path, 'r') as f:
        return json.load(f)
    
def save_pickle(obj, path):
    path = ARTIFACT_DIR / path if not os.path.isabs(path) else path
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    path = ARTIFACT_DIR / path if not os.path.isabs(path) else path
    with open(path, 'rb') as f:
        return pickle.load(f)