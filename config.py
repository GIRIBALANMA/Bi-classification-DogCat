import os

# Base directory anchor (resolves paths dynamically regardless of execution CWD)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model and training hyper-parameters
IMG_SIZE = 100
BATCH_SIZE = 32
EPOCHS = 15

# Default file paths dynamically anchored to project root
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "dog_cat_model.h5")
DEFAULT_PREDICTIONS_PATH = os.path.join(BASE_DIR, "test_predictions.npy")
DEFAULT_TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
DEFAULT_TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
