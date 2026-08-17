import os
import sys
import numpy as np
from PIL import Image
from tensorflow import keras

try:
    from config import IMG_SIZE, DEFAULT_MODEL_PATH
except ImportError:
    from ..config import IMG_SIZE, DEFAULT_MODEL_PATH


class DogCatPredictor:
    """Inference engine for loading trained Dog/Cat model and predicting image labels."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        """Initialize predictor with trained model."""
        self.IMG_SIZE = IMG_SIZE
        self.model_path = model_path
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model from disk."""
        if not os.path.exists(self.model_path):
            print(f"❌ Error: Model file '{self.model_path}' not found!")
            print("Please run 'python train.py' first to train the model.")
            sys.exit(1)
        
        print(f"Loading model from {self.model_path}...")
        self.model = keras.models.load_model(self.model_path)
        print("✓ Model loaded successfully!\n")
    
    def preprocess_image(self, image_path):
        """Load and preprocess a single image file into normalized numpy array batch."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.IMG_SIZE, self.IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_path, verbose=True):
        """
        Predict if an image contains a Dog or a Cat.
        
        Args:
            image_path: Path to the target image file.
            verbose: If True, prints prediction results to console.
        
        Returns:
            Dict containing 'class', 'confidence', and 'raw_score'.
        """
        img_array = self.preprocess_image(image_path)
        prediction = self.model.predict(img_array, verbose=0)[0][0]
        
        if prediction > 0.5:
            predicted_class = "Dog"
            confidence = float(prediction)
        else:
            predicted_class = "Cat"
            confidence = float(1 - prediction)
        
        result = {
            'class': predicted_class,
            'confidence': confidence,
            'raw_score': float(prediction)
        }
        
        if verbose:
            print(f"Image: {os.path.basename(image_path)}")
            print(f"Prediction: {predicted_class}")
            print(f"Confidence: {confidence*100:.2f}%")
            print("-" * 40)
        
        return result
    
    def predict_batch(self, image_paths):
        """Predict multiple image files in batch."""
        results = []
        print(f"Predicting {len(image_paths)} images...\n")
        
        for img_path in image_paths:
            try:
                result = self.predict(img_path)
                results.append(result)
            except Exception as e:
                print(f"Error with {img_path}: {e}\n")
        
        return results
