# ReliefF.py

import os
import cv2
import numpy as np
from skrebate import ReliefF

def extract_features_from_yolo_folder(folder):
    images_folder = os.path.join(folder, 'images')
    labels_folder = os.path.join(folder, 'labels')

    X, y = [], []

    if not os.path.exists(images_folder):
        return np.array([]), np.array([])

    for img_file in os.listdir(images_folder):
        if not img_file.lower().endswith(('.jpg', '.png')):
            continue
        img_path = os.path.join(images_folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        feature_vector = []
        for c in range(img.shape[2]):
            channel = img[:, :, c]
            feature_vector.extend([
                np.mean(channel),
                np.std(channel),
                np.min(channel),
                np.max(channel)
            ])
        X.append(feature_vector)

        # label
        label_file = os.path.join(
            labels_folder,
            img_file.replace('.jpg', '.txt').replace('.png', '.txt')
        )
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                lines = f.readlines()
            if len(lines) > 0:
                try:
                    cls = int(lines[0].split()[0])
                except ValueError:
                    cls = -1
            else:
                cls = -1
        else:
            cls = -1
        y.append(cls)

    return np.array(X), np.array(y)

if __name__ == "__main__":
    color_spaces = [
        '-R', '-G', '-B_rgb', '-Y', '-Cb', '-Cr',
        '-H', '-S', '-I', '-L', '-a', '-b_lab'
    ]

    for cs in color_spaces:
        folder = f'./colorspaces_3k/calamansi-augmented-dataset{cs}/train'
        print(f"{cs}: Loading...", end=" ", flush=True)
        X, y = extract_features_from_yolo_folder(folder)

        if X.size == 0 or y.size == 0 or len(np.unique(y)) < 2:
            print("Skipped (no valid data)")
            continue

        relief = ReliefF(n_neighbors=100, n_features_to_select=10)
        relief.fit(X, y)

        print(f"Done ({len(X)} samples, {X.shape[1]} features, {len(np.unique(y))} classes) | Scores: {relief.feature_importances_}")
