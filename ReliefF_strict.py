import os
import cv2
import numpy as np
from sklearn.neighbors import NearestNeighbors

# -----------------------------------------
# ReliefF strict implementation (from paper)
# -----------------------------------------
def diff(val1, val2, discrete=False):
    if discrete:
        return 0 if val1 == val2 else 1
    else:
        return abs(val1 - val2)

def reliefF(X, y, m=None, k=10):
    n_samples, n_features = X.shape
    if m is None:
        m = n_samples  # number of samples to draw
    
    classes, class_counts = np.unique(y, return_counts=True)
    priors = {c: count / n_samples for c, count in zip(classes, class_counts)}
    
    W = np.zeros(n_features)
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)

    for _ in range(m):
        idx = np.random.randint(0, n_samples)
        D, D_class = X[idx], y[idx]

        _, neighbors = nn.kneighbors([D], n_neighbors=k+1, return_distance=True)
        neighbors = neighbors[0][1:]

        Hj = [n for n in neighbors if y[n] == D_class][:k]
        Mj = {c: [n for n in neighbors if y[n] == c][:k] for c in classes if c != D_class}

        for A in range(n_features):
            for h in Hj:
                W[A] -= diff(D[A], X[h, A]) / (m * k)
            for c in Mj:
                for mj in Mj[c]:
                    W[A] += (priors[c] / (1 - priors[D_class])) * (diff(D[A], X[mj, A]) / (m * k))
    return W

# -----------------------------------------
# Dataset loader
# -----------------------------------------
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

# -----------------------------------------
# Main loop
# -----------------------------------------
if __name__ == "__main__":
    color_spaces = [
        '-R', '-G', '-B_rgb', '-Y', '-Cb', '-Cr',
        '-H', '-S', '-I', '-L', '-a', '-b_lab',
        '-H_hsv', '-S_hsv', '-V_hsv',
        '-RGB', '-HSV'
    ]

    for cs in color_spaces:
        folder = f'./colorspaces_3k/calamansi-augmented-dataset{cs}/train'
        print(f"{cs}: Loading...", end=" ", flush=True)
        X, y = extract_features_from_yolo_folder(folder)

        if X.size == 0 or y.size == 0 or len(np.unique(y)) < 2:
            print("Skipped (no valid data)")
            continue

        scores = reliefF(X, y, m=200, k=10)
        print(f"Done ({len(X)} samples, {X.shape[1]} features, {len(np.unique(y))} classes) | Scores: {np.round(scores, 6)}")
