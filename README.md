# 🐶🐱 Bi-classification Dog vs Cat TensorFlow Model

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.10+](https://img.shields.io/badge/TensorFlow-2.10+-FF6F00.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular, production-ready Deep Learning pipeline for binary image classification (**Dog vs. Cat**) using TensorFlow and Keras. Built with a custom Convolutional Neural Network (CNN), dynamic data pipelines (`tf.data.Dataset`), inline data augmentation, and dual CLI/Python inference APIs.

---

## 🌟 Key Features

- **Modular Architecture**: Clean separation of concerns into `config`, `data`, `models`, `utils`, and `inference` modules.
- **Dynamic Data Pipeline**: Efficient image streaming, resizing, and batch prefetching via `tf.data.Dataset`.
- **Inline Data Augmentation**: Embedded horizontal flips, rotations, and zoom layers inside model construction to mitigate overfitting.
- **Hardware Acceleration**: Automatic GPU memory growth configuration for optimal VRAM allocation.
- **Flexible Inference API**: Interactive CLI interface, single/batch prediction helper, and standard Python package import interface.
- **Backward Compatibility**: Preserved legacy wrappers (`app.py`, `train_model.py`) for existing script integrations.

---

## 📁 Repository Structure

```text
dogcat/
├── config.py                 # Central hyper-parameters & dynamic path resolution
├── utils.py                  # Hardware/GPU memory safety configuration
├── data/
│   ├── __init__.py           # Package exports for data module
│   ├── loader.py             # Image path scanner & dataset label parser
│   └── dataset.py            # TensorFlow image loading & tf.data.Dataset creation
├── models/
│   ├── __init__.py           # Package exports for models module
│   └── cnn.py                # CNN model architecture definition & compilation
├── inference/
│   ├── __init__.py           # Package exports for inference module
│   └── predictor.py          # DogCatPredictor inference engine
├── train.py                  # Main entry point for training pipeline execution
├── predict.py                # Main entry point for CLI image predictions
├── app.py                    # Legacy wrapper for DogCatPredictor & CLI
├── train_model.py            # Legacy wrapper for run_training()
├── requirements.txt          # Project dependencies
├── pyproject.toml            # Build system metadata & dependencies
├── setup.py                  # Package installer script
├── LICENSE                   # MIT License
└── README.md                 # Project documentation
```

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/GIRIBALANMA/Bi-classification-DogCat.git
cd Bi-classification-DogCat
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. (Optional) Install as Editable Package
```bash
pip install -e .
```

---

## 📊 Dataset Setup

Organize your image dataset inside the `dataset/` directory as follows:

```text
dataset/
├── train/
│   ├── cat.1.jpg
│   ├── cat.2.jpg
│   ├── dog.1.jpg
│   └── dog.2.jpg
└── test/
    ├── 1.jpg
    ├── 2.jpg
    └── 3.jpg
```

- **Training data**: Files in `dataset/train/` must start with `dog` or `cat` (e.g., `dog.100.jpg`, `cat.5.jpg`).
- **Test data**: Unlabeled files in `dataset/test/`.

---

## 🚀 Model Training

Run the training pipeline script:

```bash
python train.py
```

*OR using the legacy wrapper:*
```bash
python train_model.py
```

*OR via CLI entry point (if package installed):*
```bash
dogcat-train
```

**Training Workflow Output**:
- Automatically splits `dataset/train/` into 80% train / 20% validation sets.
- Trains CNN for 15 epochs with binary cross-entropy loss.
- Evaluates test predictions and saves results to `test_predictions.npy`.
- Saves trained model to `dog_cat_model.h5`.

---

## 🔍 Inference & Prediction

### CLI Usage (Interactive Mode)
Run `predict.py` without arguments for interactive prompting:

```bash
python predict.py
```

### CLI Usage (Single File)
Pass the image path directly:

```bash
python predict.py /path/to/sample_image.jpg
```

*Output:*
```text
==================================================
DOG vs CAT PREDICTOR
==================================================

Loading model from /path/to/dog_cat_model.h5...
✓ Model loaded successfully!

Image: sample_image.jpg
Prediction: Dog
Confidence: 98.45%
----------------------------------------
```

### Python API Usage
You can import `DogCatPredictor` directly in your Python code:

```python
from inference.predictor import DogCatPredictor

# Initialize predictor (loads default dog_cat_model.h5)
predictor = DogCatPredictor()

# Single image prediction
result = predictor.predict("path/to/image.jpg")
print(f"Class: {result['class']}, Confidence: {result['confidence']:.2%}")

# Batch image prediction
results = predictor.predict_batch(["image1.jpg", "image2.jpg"])
```

---

## 🧠 Model Architecture

The custom Convolutional Neural Network consists of sequential feature extraction blocks:

```text
Input (100x100x3) ──> Data Augmentation (Flip, Rotation, Zoom)
                   ──> Conv2D(32, 3x3, ReLU) ──> MaxPooling2D
                   ──> Conv2D(64, 3x3, ReLU) ──> MaxPooling2D
                   ──> Conv2D(128, 3x3, ReLU) ──> MaxPooling2D
                   ──> Conv2D(128, 3x3, ReLU) ──> MaxPooling2D
                   ──> GlobalAveragePooling2D
                   ──> Dense(128, ReLU) ──> Dropout(0.5)
                   ──> Dense(1, Sigmoid) ──> Output [0 = Cat, 1 = Dog]
```

---

## 📜 License

Distributed under the [MIT License](LICENSE). Built by [GIRIBALANMA](https://github.com/GIRIBALANMA).
