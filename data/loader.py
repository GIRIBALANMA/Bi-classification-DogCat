import os
import numpy as np


def get_labeled_image_paths(directory):
    """For TRAIN data: labels inferred from filename (dog=1, cat=0)"""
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
