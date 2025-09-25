import os
import cv2
import numpy as np
from tqdm import tqdm
import shutil

# -----------------------------
# Conversion functions
# -----------------------------
def rgb_to_ycbcr_channels(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    R, G, B = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]

    Y  = 0.299*R + 0.587*G + 0.114*B
    Cb = 0.564*(B - Y) + 128
    Cr = 0.713*(R - Y) + 128

    Y  = np.clip(Y,  0, 255).astype(np.uint8)
    Cb = np.clip(Cb, 0, 255).astype(np.uint8)
    Cr = np.clip(Cr, 0, 255).astype(np.uint8)

    return Y, Cb, Cr

def rgb_to_hsi_channels(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    R, G, B = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]

    I = (R + G + B) / 3.0
    min_val = np.minimum(np.minimum(R, G), B)
    S = 1 - (3 / (R + G + B + 1e-6)) * min_val

    num = 0.5 * ((R - G) + (R - B))
    den = np.sqrt((R - G)**2 + (R - B)*(G - B)) + 1e-6
    theta = np.arccos(np.clip(num / den, -1, 1))

    H = np.where(B <= G, theta, 2*np.pi - theta)
    H = H / (2*np.pi)

    H = np.clip(H * 255, 0, 255).astype(np.uint8)
    S = np.clip(S * 255, 0, 255).astype(np.uint8)
    I = np.clip(I * 255, 0, 255).astype(np.uint8)

    return H, S, I

def rgb_to_lab_channels(image):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)

    R = img_rgb[:, :, 0]
    G = img_rgb[:, :, 1]
    B = img_rgb[:, :, 2]

    L = 0.213 * R + 0.715 * G + 0.072 * B
    a = 0.326 * R - 0.499 * G + 0.173 * B + 128
    b = 0.122 * R + 0.379 * G - 0.500 * B + 128

    L = np.clip(L, 0, 255).astype(np.uint8)
    a = np.clip(a, 0, 255).astype(np.uint8)
    b = np.clip(b, 0, 255).astype(np.uint8)

    return L, a, b

# -----------------------------
# Wrapper: pick channel
# -----------------------------
def convert_image(image, channel="Cr"):
    if channel in ["Y", "Cb", "Cr"]:
        Y, Cb, Cr = rgb_to_ycbcr_channels(image)
        mapping = {"Y": Y, "Cb": Cb, "Cr": Cr}
        out = mapping[channel]
    elif channel in ["H", "S", "I"]:
        H, S, I = rgb_to_hsi_channels(image)
        mapping = {"H": H, "S": S, "I": I}
        out = mapping[channel]
    elif channel in ["R", "G", "B"]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        R, G, B = cv2.split(rgb)
        mapping = {"R": R, "G": G, "B": B}
        out = mapping[channel]
    elif channel in ["L", "a", "b"]:
        L, a_ch, b_ch = rgb_to_lab_channels(image)
        mapping = {"L": L, "a": a_ch, "b": b_ch}
        out = mapping[channel]
    else:
        raise ValueError("Unsupported channel.")

    out_3ch = cv2.merge([out, out, out])
    return out_3ch

# -----------------------------
# Dataset Conversion
# -----------------------------
def convert_dataset(dataset_path, output_path, channel="Cr"):
    if os.path.exists(output_path):
        print(f"[SKIP] {channel} already exists at {output_path}")
        return

    for split in ["train", "valid", "test"]:
        os.makedirs(os.path.join(output_path, split, "images"), exist_ok=True)
        shutil.copytree(
            os.path.join(dataset_path, split, "labels"),
            os.path.join(output_path, split, "labels")
        )

    for split in ["train", "valid", "test"]:
        img_dir = os.path.join(dataset_path, split, "images")
        out_dir = os.path.join(output_path, split, "images")

        for img_name in tqdm(os.listdir(img_dir), desc=f"Processing {split}-{channel}"):
            img_path = os.path.join(img_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            converted = convert_image(img, channel)
            out_path = os.path.join(out_dir, os.path.splitext(img_name)[0] + ".png")
            cv2.imwrite(out_path, converted)

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    DATASET_PATH = "calamansi-augmented-dataset"

    channels = {
        "Y": "Y", "Cb": "Cb", "Cr": "Cr",          # YCbCr
        "H": "H", "S": "S", "I": "I",              # HSI
        "R": "R", "G": "G", "B": "B_rgb",          # RGB (disambiguated)
        "L": "L", "a": "a", "b": "b_lab",          # Lab (disambiguated)
    }

    for ch, suffix in channels.items():
        OUTPUT_PATH = f"colorspaces_3k/calamansi-augmented-dataset-{suffix}"
        if os.path.exists(OUTPUT_PATH):
            print(f"[SKIP] {ch} already exists at {OUTPUT_PATH}")
            continue
        print(f"\n[INFO] Converting dataset for channel: {ch}")
        convert_dataset(DATASET_PATH, OUTPUT_PATH, channel=ch)

