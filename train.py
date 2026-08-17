import os
import sys

# Bootstrap project root directory into sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    IMG_SIZE,
    EPOCHS,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_TRAIN_DIR,
    DEFAULT_TEST_DIR,
)
from utils import setup_gpu_memory_growth
from data.loader import get_labeled_image_paths, get_unlabeled_image_paths
from data.dataset import create_labeled_dataset, create_unlabeled_dataset
from models.cnn import create_model


def run_training(
    train_dir=DEFAULT_TRAIN_DIR,
    test_dir=DEFAULT_TEST_DIR,
    model_save_path=DEFAULT_MODEL_PATH,
    predictions_save_path=DEFAULT_PREDICTIONS_PATH,
):
    """Orchestrates model training, evaluation on validation split, and test set inference."""
    print("=" * 60)
    print("SYSTEM CHECK")
    print("=" * 60)

    gpus = setup_gpu_memory_growth()
    if gpus:
        print(f"✓ GPU detected: {gpus[0].name}")
    else:
        print("⚠ Running on CPU")

    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_paths, train_labels = get_labeled_image_paths(train_dir)
    test_paths = get_unlabeled_image_paths(test_dir)

    print(f"✓ Train images: {len(train_paths)}")
    print(f"✓ Test images (unlabeled): {len(test_paths)}")

    # Train / Validation split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths,
        train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels,
    )

    print(f"✓ Training: {len(train_paths)}")
    print(f"✓ Validation: {len(val_paths)}")

    # Datasets
    train_ds = create_labeled_dataset(train_paths, train_labels, training=True)
    val_ds = create_labeled_dataset(val_paths, val_labels, training=False)
    test_ds = create_unlabeled_dataset(test_paths)

    # Model
    model = create_model(img_size=IMG_SIZE)
    model.build((None, IMG_SIZE, IMG_SIZE, 3))
    model.summary()

    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds)

    print("\n" + "=" * 60)
    print("PREDICTING TEST SET")
    print("=" * 60)

    predictions = model.predict(test_ds)

    # Save predictions & model
    np.save(predictions_save_path, predictions)
    model.save(model_save_path)

    print(f"\n✓ Model saved: {model_save_path}")
    print(f"✓ Predictions saved: {predictions_save_path}")
    print("=" * 60)


if __name__ == "__main__":
    run_training()
