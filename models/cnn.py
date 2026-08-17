import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    from config import IMG_SIZE
except ImportError:
    from ..config import IMG_SIZE


def create_model(img_size=IMG_SIZE):
    """
    Constructs and compiles the CNN architecture with inline data augmentation.
    
    Args:
        img_size: Input spatial dimension (height and width).
        
    Returns:
        Compiled tf.keras.Model.
    """
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])

    model = keras.Sequential([
        data_augmentation,
        layers.Conv2D(32, 3, activation='relu', input_shape=(img_size, img_size, 3)),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model
