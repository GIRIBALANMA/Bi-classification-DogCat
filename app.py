import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import os
import sys

class DogCatPredictor:
    def __init__(self, model_path='dog_cat_model.h5'):
        """Initialize predictor with trained model"""
        self.IMG_SIZE = 100
        self.model_path = model_path
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        if not os.path.exists(self.model_path):
            print(f"❌ Error: Model file '{self.model_path}' not found!")
            print("Please run 'python train_model.py' first to train the model.")
            sys.exit(1)
        
        print(f"Loading model from {self.model_path}...")
        self.model = keras.models.load_model(self.model_path)
        print("✓ Model loaded successfully!\n")
    
    def preprocess_image(self, image_path):
        """Load and preprocess a single image"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.IMG_SIZE, self.IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_path, verbose=True):
        """
        Predict if image is a dog or cat
        
        Args:
            image_path: Path to the image file
            verbose: Print results (default True)
        
        Returns:
            dict with 'class', 'confidence', and 'raw_score'
        """
        # Preprocess image
        img_array = self.preprocess_image(image_path)
        
        # Make prediction
        prediction = self.model.predict(img_array, verbose=0)[0][0]
        
        # Interpret results
        if prediction > 0.5:
            predicted_class = "Dog"
            confidence = prediction
        else:
            predicted_class = "Cat"
            confidence = 1 - prediction
        
        result = {
            'class': predicted_class,
            'confidence': confidence,
            'raw_score': prediction
        }
        
        if verbose:
            print(f"Image: {os.path.basename(image_path)}")
            print(f"Prediction: {predicted_class}")
            print(f"Confidence: {confidence*100:.2f}%")
            print("-" * 40)
        
        return result
    
    def predict_batch(self, image_paths):
        """Predict multiple images at once"""
        results = []
        print(f"Predicting {len(image_paths)} images...\n")
        
        for img_path in image_paths:
            try:
                result = self.predict(img_path)
                results.append(result)
            except Exception as e:
                print(f"Error with {img_path}: {e}\n")
        
        return results


def main():
    """Main function for command-line usage"""
    print("=" * 50)
    print("DOG vs CAT PREDICTOR")
    print("=" * 50 + "\n")
    
    # Initialize predictor
    predictor = DogCatPredictor()
    
    # Check if image path provided as argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        predictor.predict(image_path)
    else:
        # Interactive mode
        print("Interactive Mode")
        print("Type 'quit' or 'exit' to stop\n")
        
        while True:
            path = input("Enter image path: ").strip()
            image_path = path[1:-1] if path.startswith('"') and path.endswith('"') else path
            
            if image_path.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not image_path:
                continue
            
            try:
                predictor.predict(image_path)
            except Exception as e:
                print(f"❌ Error: {e}\n")


# Example usage in code
if __name__ == "__main__":
    main()

# Alternative: Use as a module
# from app import DogCatPredictor
# predictor = DogCatPredictor()
# result = predictor.predict('path/to/image.jpg')
# print(result)