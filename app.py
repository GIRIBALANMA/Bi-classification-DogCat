"""
Backward-compatible wrapper for DogCatPredictor and CLI prediction.
Re-exports DogCatPredictor from inference.predictor.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.predictor import DogCatPredictor
from predict import main

if __name__ == "__main__":
    main()