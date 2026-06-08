import os
import numpy as np
import cv2
from scipy.io import loadmat
from scipy.signal import hilbert
from scipy.ndimage import convolve1d
from scipy.special import eval_hermite

# ============================================================
# PATHS
# ============================================================
mat_files_dir = r"D:\Thesis\DSP-LAB\OASBUD dataset"
out_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\Hscan_images\All_full_hscan"

os.makedirs(out_dir, exist_ok=True)

# ============================================================
# PARAMETERS
# ============================================================
Fs = 40e6
Nker = 256
DR = 60
out_size = 299

gh2_shift = 1.4
gh8_shift = 1.4

# ============================================================
# LOAD OASBUD MAT FILE
# ============================================================
mat_files = [f for f in os.listdir(mat_files_dir) if f.lower().endswith(".mat")]

if len(mat_files) == 0:
    raise ValueError("No .mat file found.")

mat_path = os.path.join(mat_files_dir, mat_files[0])
S = loadmat(mat_path, simplify_cells=True)
data = S["data"]

# ============================================================
# CREATE GH2 AND GH8 KERNELS
# ============================================================
t = np.linspace(-0.68125e-6, 0.68125e-6, Nker)

x2 = gh2_shift * t * Fs
gh2 = eval_hermite(2, x2) * np.exp(-(x2 ** 2))
gh2 = gh2 * np.hamming(Nker)
gh2 = gh2 / np.sqrt(np.sum(gh2 ** 2) + 1e-12)

x8 = gh8_shift * t * Fs
gh8 = eval_hermite(8, x8) * np.exp(-(x8 ** 2))
gh8 = gh8 * np.hamming(Nker)
gh8 = gh8 / np.sqrt(np.sum(gh8 ** 2) + 1e-12)

# ============================================================
# PROCESS ALL CASES AND RF FIELDS
# ============================================================
for case_idx in range(len(data)):

    case_data = data[case_idx]

    class_value = int(case_data["class"])

    if class_value == 0:
        label = "benign"
    elif class_value == 1:
        label = "malignant"
    else:
        print(f"Skipping case {case_idx+1}: unknown class")
        continue

    for rf_num in [1, 2]:

        rf_name = f"rf{rf_num}"

        if rf_name not in case_data:
            continue

        rf = np.asarray(case_data[rf_name], dtype=np.float64)

        # ----------------------------------------------------
        # GH filtering along axial direction
        # ----------------------------------------------------
        conv2 = convolve1d(rf, gh2, axis=0, mode="reflect")
        conv8 = convolve1d(rf, gh8, axis=0, mode="reflect")

        # ----------------------------------------------------
        # Hilbert envelope
        # ----------------------------------------------------
        env2 = np.abs(hilbert(conv2, axis=0))
        env8 = np.abs(hilbert(conv8, axis=0))

        eps = 1e-12

        # ----------------------------------------------------
        # Separate channel normalization
        # This is the important part that matched the paper.
        # ----------------------------------------------------
        env2_norm = env2 / (np.max(env2) + eps)
        env8_norm = env8 / (np.max(env8) + eps)

        # ----------------------------------------------------
        # Dominant red/blue decision
        # ----------------------------------------------------
        red_mask = env2_norm >= env8_norm
        blue_mask = env8_norm > env2_norm

        # ----------------------------------------------------
        # Log compression for display
        # ----------------------------------------------------
        env2_db = 20 * np.log10(env2_norm + eps)
        env8_db = 20 * np.log10(env8_norm + eps)

        env2_db = np.maximum(env2_db, -DR)
        env8_db = np.maximum(env8_db, -DR)

        img2 = (env2_db + DR) / DR
        img8 = (env8_db + DR) / DR

        # ----------------------------------------------------
        # Create full H-scan image
        # GH2 -> Red
        # GH8 -> Blue
        # Green = 0
        # ----------------------------------------------------
        R = np.zeros_like(img2, dtype=np.float32)
        G = np.zeros_like(img2, dtype=np.float32)
        B = np.zeros_like(img8, dtype=np.float32)

        R[red_mask] = img2[red_mask]
        B[blue_mask] = img8[blue_mask]

        hscan = np.stack([R, G, B], axis=-1)
        hscan = np.clip(hscan, 0, 1)

        # ----------------------------------------------------
        # Resize to 299x299
        # ----------------------------------------------------
        hscan_299 = cv2.resize(hscan, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

        # ----------------------------------------------------
        # Save image
        # filename: case_rf_label.png
        # example: 1_1_benign.png
        # ----------------------------------------------------
        filename = f"{case_idx+1}_{rf_num}_{label}.png"
        save_path = os.path.join(out_dir, filename)

        hscan_uint8 = (hscan_299 * 255).astype(np.uint8)
        hscan_bgr = cv2.cvtColor(hscan_uint8, cv2.COLOR_RGB2BGR)

        cv2.imwrite(save_path, hscan_bgr)

        print("Saved:", save_path)

print("Done. All full H-scan images saved.")