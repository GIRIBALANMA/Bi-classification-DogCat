import tensorflow as tf

try:
    from config import IMG_SIZE, BATCH_SIZE
except ImportError:
    from ..config import IMG_SIZE, BATCH_SIZE


def load_and_preprocess_image(path, img_size=IMG_SIZE):
    """Reads image file, decodes JPEG, resizes to target dimension, and normalizes pixels to [0, 1]."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (img_size, img_size))
    img = tf.cast(img, tf.float32) / 255.0
    return img


def create_labeled_dataset(image_paths, labels, img_size=IMG_SIZE, batch_size=BATCH_SIZE, training=True):
    """Creates a batched tf.data.Dataset with images and labels."""
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if training:
        dataset = dataset.shuffle(buffer_size=1000)

    dataset = dataset.map(
        lambda x, y: (load_and_preprocess_image(x, img_size), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def create_unlabeled_dataset(image_paths, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Creates a batched tf.data.Dataset for unlabeled test images."""
    dataset = tf.data.Dataset.from_tensor_slices(image_paths)

    dataset = dataset.map(
        lambda x: load_and_preprocess_image(x, img_size),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
