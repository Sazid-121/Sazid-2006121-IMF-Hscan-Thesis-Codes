import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
from scipy.io import loadmat
from scipy.signal import hilbert, convolve
from scipy.special import eval_hermite

# ============================================================
# PATHS
# ============================================================
mat_files_dir = r"D:\Thesis\DSP-LAB\OASBUD dataset"

paper_benign_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\benign"
paper_malignant_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\malignant"

out_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\Generated Hscan"
os.makedirs(out_dir, exist_ok=True)

# ============================================================
# CASE LISTS
# format: "case_rf"
# 33_1 = case 33, rf1
# ============================================================
benign_formation = ["33_1", "21_1", "5_1", "50_1", "12_1", "47_1"]
# benign_formation = []

malignant_formation = ["91_2", "88_1", "85_1", "4_1", "6_1", "20_1"]
# malignant_formation = []

# ============================================================
# H-scan parameters
# ============================================================
Fs = 40e6
Nker = 256
DR = 70
out_size = 256

gh2_shift = 1.4
gh8_shift = 1.4

# ============================================================
# Load OASBUD .mat file
# ============================================================
mat_files = [f for f in os.listdir(mat_files_dir) if f.lower().endswith(".mat")]
mat_path = os.path.join(mat_files_dir, mat_files[0])

S = loadmat(mat_path, simplify_cells=True)
data = S["data"]

# ============================================================
# Create GH2 and GH8 kernels
# ============================================================
t = np.linspace(-0.68125e-6, 0.68125e-6, Nker)

x2 = gh2_shift * t * Fs
gh2 = eval_hermite(2, x2) * np.exp(-(x2**2))
# gh2 = gh2 * np.hamming(Nker)
gh2 = gh2 / np.sqrt(np.sum(gh2**2))

x8 = gh8_shift * t * Fs
gh8 = eval_hermite(8, x8) * np.exp(-(x8**2))
# gh8 = gh8 * np.hamming(Nker)
gh8 = gh8 / np.sqrt(np.sum(gh8**2))

# ============================================================
# Helper blocks
# ============================================================
def log_compress(env, DR=50):
    eps = 1e-12
    env = np.maximum(env, eps)
    env_db = 20 * np.log10(env / np.max(env))
    env_db = np.maximum(env_db, -DR)
    return (env_db + DR) / DR


def make_hscan_roi(case_num, rf_num):
    case_data = data[case_num - 1]

    rf_name = f"rf{rf_num}"
    roi_name = f"roi{rf_num}"

    rf = np.asarray(case_data[rf_name], dtype=np.float64)
    roi = np.asarray(case_data[roi_name]) > 0

    conv2 = convolve(rf, gh2[:, None], mode="same")
    conv8 = convolve(rf, gh8[:, None], mode="same")

    env2 = np.abs(hilbert(conv2, axis=0))
    env8 = np.abs(hilbert(conv8, axis=0))

    # =====================================================
    # IMPORTANT:
    # Red/blue dominance must be decided from absolute
    # envelope values, before log compression.
    # =====================================================
    # red_mask = env2 >= env8
    # blue_mask = env8 > env2
    red_mask = (env2 / np.max(env2[roi])) >= (env8 / np.max(env8[roi]))
    blue_mask = (env2 / np.max(env2[roi])) < (env8 / np.max(env8[roi]))

    # =====================================================
    # Use common reference for both GH2 and GH8.
    # This preserves relative strength between red and blue.
    # =====================================================
    eps = 1e-12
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

    hscan = np.stack([R, G, B], axis=-1)

    # Keep only ROI, outside ROI black
    hscan[~roi] = 0

    ys, xs = np.where(roi)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    hscan_crop = hscan[y1:y2+1, x1:x2+1]
    hscan_crop = cv2.resize(hscan_crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    return np.clip(hscan_crop, 0, 1)

def read_paper_image(folder, name):
    possible_ext = [".png", ".jpg", ".jpeg", ".bmp", ".tif"]
    img_path = None

    for ext in possible_ext:
        p = os.path.join(folder, name + ext)
        if os.path.exists(p):
            img_path = p
            break

    if img_path is None:
        raise FileNotFoundError(f"Paper image not found for {name}")

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S_ch = hsv[:, :, 1]
    V_ch = hsv[:, :, 2]

    mask = (S_ch > 60) & (V_ch > 40)

    ys, xs = np.where(mask)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    img = img[y1:y2+1, x1:x2+1]
    img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    img = img.astype(np.float32) / 255.0

    # remove any non-colored border after resizing
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)
    img[~mask] = 0

    return img


def local_normalize(img):
    img = img.copy().astype(np.float32)

    mask = np.sum(img, axis=2) > 0.03

    for c in [0, 2]:
        vals = img[:, :, c][mask]
        if vals.size > 0 and vals.max() > 0:
            img[:, :, c] = img[:, :, c] / vals.max()

    img[:, :, 1] = 0
    img[~mask] = 0

    return np.clip(img, 0, 1)


def evaluate_pattern(img1, img2):
    mask1 = np.sum(img1, axis=2) > 0.05
    mask2 = np.sum(img2, axis=2) > 0.05

    union = mask1 | mask2
    inter = mask1 & mask2

    iou = inter.sum() / (union.sum() + 1e-12)

    d1 = img1[:, :, 0] - img1[:, :, 2]
    d2 = img2[:, :, 0] - img2[:, :, 2]

    if inter.sum() > 10:
        color_agreement = np.mean((d1[inter] > 0) == (d2[inter] > 0))
    else:
        color_agreement = 0

    if union.sum() > 10:
        a = d1[union].ravel()
        b = d2[union].ravel()
        corr = np.corrcoef(a, b)[0, 1]
        if np.isnan(corr):
            corr = 0
    else:
        corr = 0

    red_ratio_1 = np.mean(d1[mask1] > 0) if mask1.sum() > 0 else 0
    red_ratio_2 = np.mean(d2[mask2] > 0) if mask2.sum() > 0 else 0

    blue_ratio_1 = 1 - red_ratio_1
    blue_ratio_2 = 1 - red_ratio_2

    score = 100 * (0.35 * iou + 0.35 * color_agreement + 0.30 * max(corr, 0))

    return iou, color_agreement, corr, red_ratio_1, red_ratio_2, blue_ratio_1, blue_ratio_2, score


def run_comparison(case_list, paper_dir, group_name):
    results = []

    n = len(case_list)
    if n == 0:
        print(f"No cases given for {group_name}")
        return

    fig, axes = plt.subplots(n, 3, figsize=(10, 3.3 * n))

    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, item in enumerate(case_list):
        case_num, rf_num = item.split("_")
        case_num = int(case_num)
        rf_num = int(rf_num)

        formed = make_hscan_roi(case_num, rf_num)
        paper = read_paper_image(paper_dir, item)

        formed_norm = local_normalize(formed)
        paper_norm = local_normalize(paper)

        iou, agree, corr, r1, r2, b1, b2, score = evaluate_pattern(formed_norm, paper_norm)

        axes[row, 0].imshow(formed)
        axes[row, 0].set_title(f"{item} | formed ROI")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(formed_norm)
        axes[row, 1].set_title(f"formed normalized")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(paper_norm)
        axes[row, 2].set_title(f"paper normalized\nscore={score:.1f}%")
        axes[row, 2].axis("off")

        results.append({
            "group": group_name,
            "case_rf": item,
            "mask_IoU": iou,
            "red_blue_agreement": agree,
            "pattern_correlation": corr,
            "formed_red_ratio": r1,
            "paper_red_ratio": r2,
            "formed_blue_ratio": b1,
            "paper_blue_ratio": b2,
            "overall_pattern_score": score
        })

    plt.suptitle(f"{group_name.upper()} H-scan comparison", fontsize=16)
    plt.tight_layout()

    fig_path = os.path.join(out_dir, f"{group_name}_comparison.png")
    plt.savefig(fig_path, dpi=300)
    plt.show()

    df = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, f"{group_name}_comparison_metrics.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n{group_name.upper()} comparison metrics:")
    print(df)

    print(f"\nSaved figure: {fig_path}")
    print(f"Saved metrics: {csv_path}")


# ============================================================
# Run benign and malignant separately
# ============================================================
run_comparison(benign_formation, paper_benign_dir, "benign")
run_comparison(malignant_formation, paper_malignant_dir, "malignant")