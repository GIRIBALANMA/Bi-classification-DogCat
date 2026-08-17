"""
Backward-compatible wrapper for DogCatPredictor and CLI prediction.
Exports DogCatPredictor from inference.predictor.
"""
from inference.predictor import DogCatPredictor
from predict import main

if __name__ == "__main__":
    main()