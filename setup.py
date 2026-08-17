from setuptools import setup, find_packages

setup(
    name="dogcat-classifier",
    version="1.0.0",
    description="Binary Dog vs Cat Image Classification using TensorFlow & Keras CNN",
    author="GIRIBALANMA",
    url="https://github.com/GIRIBALANMA/Bi-classification-DogCat",
    packages=find_packages(),
    py_modules=["config", "utils", "train", "predict", "app", "train_model"],
    install_requires=[
        "tensorflow>=2.10.0",
        "numpy>=1.21.0",
        "Pillow>=9.0.0",
        "scikit-learn>=1.0.0",
    ],
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "dogcat-train=train:run_training",
            "dogcat-predict=predict:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
