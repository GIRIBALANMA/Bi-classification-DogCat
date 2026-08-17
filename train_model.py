import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
from sklearn.model_selection import train_test_split

# =======================
# CONFIG
# =======================
IMG_SIZE = 100
BATCH_SIZE = 32
EPOCHS = 15

# =======================
# GPU MEMORY SAFETY
# =======================
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# =======================
# DATA LOADING
# =======================
def get_labeled_image_paths(directory):
    """For TRAIN data: labels inferred from filename"""
    image_paths = []
    labels = []

    print(f"Scanning {directory}...")
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            if filename.startswith('dog'):
                labels.append(1)
            elif filename.startswith('cat'):
                labels.append(0)
            else:
                continue  # ignore invalid files

            image_paths.append(os.path.join(directory, filename))

    return image_paths, np.array(labels)


def get_unlabeled_image_paths(directory):
    """For TEST data: no labels"""
    image_paths = []

    print(f"Scanning {directory}...")
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_paths.append(os.path.join(directory, filename))

    return image_paths


# =======================
# IMAGE PIPELINE
# =======================
def load_and_preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32) / 255.0
    return img


def create_labeled_dataset(image_paths, labels, training=True):
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if training:
        dataset = dataset.shuffle(buffer_size=1000)

    dataset = dataset.map(
        lambda x, y: (load_and_preprocess_image(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def create_unlabeled_dataset(image_paths):
    dataset = tf.data.Dataset.from_tensor_slices(image_paths)

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# =======================
# MODEL
# =======================
def create_model():
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])

    model = keras.Sequential([
        data_augmentation,
        layers.Conv2D(32, 3, activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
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


# =======================
# MAIN
# =======================
def main():
    print("=" * 60)
    print("SYSTEM CHECK")
    print("=" * 60)

    if gpus:
        print(f"✓ GPU detected: {gpus[0].name}")
    else:
        print("⚠ Running on CPU")

    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_paths, train_labels = get_labeled_image_paths("dataset/train")
    test_paths = get_unlabeled_image_paths("dataset/test")

    print(f"✓ Train images: {len(train_paths)}")
    print(f"✓ Test images (unlabeled): {len(test_paths)}")

    # Train / Validation split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths,
        train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels
    )

    print(f"✓ Training: {len(train_paths)}")
    print(f"✓ Validation: {len(val_paths)}")

    # Datasets
    train_ds = create_labeled_dataset(train_paths, train_labels, training=True)
    val_ds = create_labeled_dataset(val_paths, val_labels, training=False)
    test_ds = create_unlabeled_dataset(test_paths)

    # Model
    model = create_model()
    model.build((None, IMG_SIZE, IMG_SIZE, 3))
    model.summary()


    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds
    )

    print("\n" + "=" * 60)
    print("PREDICTING TEST SET")
    print("=" * 60)

    predictions = model.predict(test_ds)

    # Save predictions
    np.save("test_predictions.npy", predictions)

    model.save("dog_cat_model.h5")

    print("\n✓ Model saved: dog_cat_model.h5")
    print("✓ Predictions saved: test_predictions.npy")
    print("=" * 60)


if __name__ == "__main__":
    main()
