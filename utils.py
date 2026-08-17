import tensorflow as tf


def setup_gpu_memory_growth():
    """Configures GPU memory growth for TensorFlow if physical GPUs are present."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"GPU memory growth setting failed: {e}")
    return gpus
