import os
import numpy as np
import cv2
from scipy.io import loadmat
from scipy.signal import hilbert, convolve
from scipy.special import eval_hermite

# ============================================================
# PATHS
# ============================================================
mat_files_dir = r"D:\Thesis\DSP-LAB\OASBUD dataset"

out_root = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\Hscan_images"

full_dir = os.path.join(out_root, "1_50dB_full_hscan")
mark_dir = os.path.join(out_root, "2_50dB_full_hscan_roi_marked")
roi_dir  = os.path.join(out_root, "3_50dB_roi_only")

os.makedirs(full_dir, exist_ok=True)
os.makedirs(mark_dir, exist_ok=True)
os.makedirs(roi_dir, exist_ok=True)

# ============================================================
# H-SCAN PARAMETERS
# Same method as your tuned comparison code
# ============================================================
Fs = 40e6
Nker = 256
DR = 50
out_size = 299

gh2_shift = 1.4
gh8_shift = 1.4

# ============================================================
# LOAD OASBUD
# ============================================================
mat_files = [f for f in os.listdir(mat_files_dir) if f.lower().endswith(".mat")]

if len(mat_files) == 0:
    raise ValueError("No .mat file found in the OASBUD folder.")

mat_path = os.path.join(mat_files_dir, mat_files[0])
S = loadmat(mat_path, simplify_cells=True)
data = S["data"]

# ============================================================
# CREATE GH2 AND GH8 KERNELS
# ============================================================
t = np.linspace(-0.68125e-6, 0.68125e-6, Nker)

x2 = gh2_shift * t * Fs
gh2 = eval_hermite(2, x2) * np.exp(-(x2 ** 2))
gh2 = gh2 / np.sqrt(np.sum(gh2 ** 2) + 1e-12)

x8 = gh8_shift * t * Fs
gh8 = eval_hermite(8, x8) * np.exp(-(x8 ** 2))
gh8 = gh8 / np.sqrt(np.sum(gh8 ** 2) + 1e-12)

# ============================================================
# PROCESS ALL CASES
# ============================================================
for case_idx in range(len(data)):

    case_data = data[case_idx]

    class_value = int(case_data["class"])

    if class_value == 0:
        label = "benign"
    elif class_value == 1:
        label = "malignant"
    else:
        print(f"Skipping case {case_idx + 1}: unknown class")
        continue

    for rf_num in [1, 2]:

        rf_name = f"rf{rf_num}"
        roi_name = f"roi{rf_num}"

        if rf_name not in case_data or roi_name not in case_data:
            continue

        rf = np.asarray(case_data[rf_name], dtype=np.float64)
        roi = np.asarray(case_data[roi_name]) > 0

        if np.sum(roi) == 0:
            print(f"Skipping case {case_idx + 1}, rf{rf_num}: empty ROI")
            continue

        # ====================================================
        # GH2 and GH8 filtering
        # ====================================================
        conv2 = convolve(rf, gh2[:, None], mode="same")
        conv8 = convolve(rf, gh8[:, None], mode="same")

        env2 = np.abs(hilbert(conv2, axis=0))
        env8 = np.abs(hilbert(conv8, axis=0))

        eps = 1e-12

        # ====================================================
        # Paper-matched dominance decision
        # Separate ROI normalization for GH2 and GH8
        # ====================================================
        env2_roi_norm = env2 / (np.max(env2[roi]) + eps)
        env8_roi_norm = env8 / (np.max(env8[roi]) + eps)

        red_mask = env2_roi_norm >= env8_roi_norm
        blue_mask = env8_roi_norm > env2_roi_norm

        # ====================================================
        # Display intensity using common reference
        # ====================================================
        common_ref = max(np.max(env2), np.max(env8), eps)

        env2_db = 20 * np.log10((env2 + eps) / common_ref)
        env8_db = 20 * np.log10((env8 + eps) / common_ref)

        env2_db = np.maximum(env2_db, -DR)
        env8_db = np.maximum(env8_db, -DR)

        img2 = (env2_db + DR) / DR
        img8 = (env8_db + DR) / DR

        R = np.zeros_like(img2, dtype=np.float32)
        G = np.zeros_like(img2, dtype=np.float32)
        B = np.zeros_like(img8, dtype=np.float32)

        R[red_mask] = img2[red_mask]
        B[blue_mask] = img8[blue_mask]

        hscan_full = np.stack([R, G, B], axis=-1)
        hscan_full = np.clip(hscan_full, 0, 1)

        # ====================================================
        # 1. Full H-scan
        # ====================================================
        full_299 = cv2.resize(hscan_full, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

        # ====================================================
        # 2. Full H-scan with ROI marked green
        # ====================================================
        roi_uint8 = roi.astype(np.uint8)

        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(roi_uint8, kernel, iterations=1)
        boundary = roi_uint8 - eroded

        boundary = cv2.dilate(boundary, kernel, iterations=2).astype(bool)

        hscan_marked = hscan_full.copy()
        hscan_marked[boundary, 0] = 0.0
        hscan_marked[boundary, 1] = 1.0
        hscan_marked[boundary, 2] = 0.0

        marked_299 = cv2.resize(hscan_marked, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

        # ====================================================
        # 3. ROI only
        # Outside ROI black, then crop ROI bounding box
        # ====================================================
        hscan_roi = hscan_full.copy()
        hscan_roi[~roi] = 0

        ys, xs = np.where(roi)
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        roi_crop = hscan_roi[y1:y2 + 1, x1:x2 + 1]
        roi_299 = cv2.resize(roi_crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

        # ====================================================
        # SAVE
        # filename example: 1_1_benign.png
        # ====================================================
        filename = f"{case_idx + 1}_{rf_num}_{label}.png"

        full_save = os.path.join(full_dir, filename)
        mark_save = os.path.join(mark_dir, filename)
        roi_save = os.path.join(roi_dir, filename)

        cv2.imwrite(full_save, cv2.cvtColor((full_299 * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(mark_save, cv2.cvtColor((marked_299 * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(roi_save, cv2.cvtColor((roi_299 * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

        print(f"Saved: {filename}")

print("Done. All 3 types of H-scan images are generated.")