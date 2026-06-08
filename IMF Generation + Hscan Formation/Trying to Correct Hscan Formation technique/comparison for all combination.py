import os
import numpy as np
import pandas as pd
import cv2
from scipy.io import loadmat
from scipy.signal import hilbert
from scipy.ndimage import convolve1d
from scipy.special import eval_hermite
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

# ============================================================
# PATHS
# ============================================================
mat_files_dir = r"D:\Thesis\DSP-LAB\OASBUD dataset"

paper_benign_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\benign"
paper_malignant_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\malignant"

out_csv_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\Generated Hscan"
os.makedirs(out_csv_dir, exist_ok=True)

final_csv_path = os.path.join(out_csv_dir, "all_combination_comparison_result.csv")
temp_csv_path = os.path.join(out_csv_dir, "all_combination_comparison_result_temp.csv")

# ============================================================
# CASE LISTS
# ============================================================
benign_formation = ["33_1", "21_1", "5_1", "50_1", "12_1", "47_1"]
malignant_formation = ["91_2", "88_1", "85_1", "4_1", "6_1", "20_1"]

# ============================================================
# PARAMETERS
# ============================================================
Fs = 40e6
Nker = 256
DR = 70
out_size = 256
NUM_WORKERS = 10

shift_values = np.round(np.arange(0.1, 3.0 + 0.001, 0.1), 1)

# ============================================================
# GLOBALS FOR WORKERS
# ============================================================
G_RF_CACHE = None
G_ROI_CACHE = None
G_PAPER_CACHE = None
G_BENIGN_LIST = None
G_MALIGNANT_LIST = None
G_ALL_CASE_NAMES = None
G_T = None
G_FS = None
G_NKER = None
G_DR = None
G_OUT_SIZE = None


def init_worker(rf_cache, roi_cache, paper_cache, benign_list, malignant_list, t, Fs, Nker, DR, out_size):
    global G_RF_CACHE, G_ROI_CACHE, G_PAPER_CACHE
    global G_BENIGN_LIST, G_MALIGNANT_LIST, G_ALL_CASE_NAMES
    global G_T, G_FS, G_NKER, G_DR, G_OUT_SIZE

    G_RF_CACHE = rf_cache
    G_ROI_CACHE = roi_cache
    G_PAPER_CACHE = paper_cache
    G_BENIGN_LIST = set(benign_list)
    G_MALIGNANT_LIST = set(malignant_list)
    G_ALL_CASE_NAMES = list(rf_cache.keys())
    G_T = t
    G_FS = Fs
    G_NKER = Nker
    G_DR = DR
    G_OUT_SIZE = out_size


def evaluate_one_combination(combo):
    gh2_shift, gh8_shift = combo

    x2 = gh2_shift * G_T * G_FS
    gh2 = eval_hermite(2, x2) * np.exp(-(x2 ** 2))
    gh2 = gh2 * np.hamming(G_NKER)
    gh2 = gh2 / np.sqrt(np.sum(gh2 ** 2) + 1e-12)

    x8 = gh8_shift * G_T * G_FS
    gh8 = eval_hermite(8, x8) * np.exp(-(x8 ** 2))
    gh8 = gh8 * np.hamming(G_NKER)
    gh8 = gh8 / np.sqrt(np.sum(gh8 ** 2) + 1e-12)

    benign_scores = []
    malignant_scores = []

    row = {
        "gh2_shift": gh2_shift,
        "gh8_shift": gh8_shift
    }

    for item in G_ALL_CASE_NAMES:
        rf = G_RF_CACHE[item]
        roi = G_ROI_CACHE[item]
        paper = G_PAPER_CACHE[item]

        # -----------------------------------------
        # H-scan formation
        # -----------------------------------------
        conv2 = convolve1d(rf, gh2, axis=0, mode='reflect')
        conv8 = convolve1d(rf, gh8, axis=0, mode='reflect')

        env2 = np.abs(hilbert(conv2, axis=0))
        env8 = np.abs(hilbert(conv8, axis=0))

        eps = 1e-12
        env2 = np.maximum(env2, eps)
        env8 = np.maximum(env8, eps)

        env2_norm = env2 / (np.max(env2[roi]) + 1e-12)
        env8_norm = env8 / (np.max(env8[roi]) + 1e-12)

        red_mask = env2_norm >= env8_norm
        blue_mask = env8_norm > env2_norm

        env2_db = 20 * np.log10(env2 / np.max(env2))
        env8_db = 20 * np.log10(env8 / np.max(env8))

        env2_db = np.maximum(env2_db, -G_DR)
        env8_db = np.maximum(env8_db, -G_DR)

        img2 = (env2_db + G_DR) / G_DR
        img8 = (env8_db + G_DR) / G_DR

        R = np.zeros_like(img2, dtype=np.float32)
        G = np.zeros_like(img2, dtype=np.float32)
        B = np.zeros_like(img8, dtype=np.float32)

        R[red_mask] = img2[red_mask]
        B[blue_mask] = img8[blue_mask]

        formed = np.stack([R, G, B], axis=-1)

        # Keep only ROI
        formed[~roi] = 0

        # Crop ROI bounding box
        ys, xs = np.where(roi)
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        formed = formed[y1:y2 + 1, x1:x2 + 1]
        formed = cv2.resize(formed, (G_OUT_SIZE, G_OUT_SIZE), interpolation=cv2.INTER_LINEAR)

        # -----------------------------------------
        # Local normalization of formed image
        # -----------------------------------------
        formed_mask = np.sum(formed, axis=2) > 0.03

        for c in [0, 2]:
            vals = formed[:, :, c][formed_mask]
            if vals.size > 0 and vals.max() > 0:
                formed[:, :, c] = formed[:, :, c] / vals.max()

        formed[:, :, 1] = 0
        formed[~formed_mask] = 0
        formed = np.clip(formed, 0, 1)

        # -----------------------------------------
        # Generalized pattern comparison
        # -----------------------------------------
        mask1 = np.sum(formed, axis=2) > 0.05
        mask2 = np.sum(paper, axis=2) > 0.05

        union = mask1 | mask2
        inter = mask1 & mask2

        if union.sum() > 0:
            iou = inter.sum() / union.sum()
        else:
            iou = 0.0

        diff1 = formed[:, :, 0] - formed[:, :, 2]
        diff2 = paper[:, :, 0] - paper[:, :, 2]

        diff1_blur = cv2.GaussianBlur(diff1.astype(np.float32), (0, 0), 2)
        diff2_blur = cv2.GaussianBlur(diff2.astype(np.float32), (0, 0), 2)

        if inter.sum() > 10:
            color_agreement = np.mean((diff1_blur[inter] > 0) == (diff2_blur[inter] > 0))
        else:
            color_agreement = 0.0

        if union.sum() > 10:
            a = diff1_blur[union].ravel()
            b = diff2_blur[union].ravel()

            if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                pattern_corr = np.corrcoef(a, b)[0, 1]
                if np.isnan(pattern_corr):
                    pattern_corr = 0.0
            else:
                pattern_corr = 0.0
        else:
            pattern_corr = 0.0

        red_ratio1 = np.mean(diff1_blur[mask1] > 0) if mask1.sum() > 0 else 0.0
        red_ratio2 = np.mean(diff2_blur[mask2] > 0) if mask2.sum() > 0 else 0.0
        ratio_similarity = 1.0 - abs(red_ratio1 - red_ratio2)

        score = 100.0 * (
            0.30 * iou +
            0.30 * color_agreement +
            0.30 * max(pattern_corr, 0.0) +
            0.10 * ratio_similarity
        )

        row[f"{item}_score"] = score

        if item in G_BENIGN_LIST:
            benign_scores.append(score)

        if item in G_MALIGNANT_LIST:
            malignant_scores.append(score)

    # -----------------------------------------
    # Aggregate stats
    # -----------------------------------------
    if len(benign_scores) > 0:
        row["benign_mean"] = float(np.mean(benign_scores))
        row["benign_std"] = float(np.std(benign_scores))
    else:
        row["benign_mean"] = np.nan
        row["benign_std"] = np.nan

    if len(malignant_scores) > 0:
        row["malignant_mean"] = float(np.mean(malignant_scores))
        row["malignant_std"] = float(np.std(malignant_scores))
    else:
        row["malignant_mean"] = np.nan
        row["malignant_std"] = np.nan

    all_scores = benign_scores + malignant_scores

    if len(all_scores) > 0:
        row["overall_mean"] = float(np.mean(all_scores))
        row["overall_std"] = float(np.std(all_scores))
    else:
        row["overall_mean"] = np.nan
        row["overall_std"] = np.nan

    return row


if __name__ == "__main__":
    # ============================================================
    # LOAD OASBUD
    # ============================================================
    mat_files = [f for f in os.listdir(mat_files_dir) if f.lower().endswith(".mat")]
    if len(mat_files) == 0:
        raise ValueError("No .mat file found in OASBUD directory.")

    mat_path = os.path.join(mat_files_dir, mat_files[0])
    S = loadmat(mat_path, simplify_cells=True)
    data = S["data"]

    # ============================================================
    # PRELOAD REQUIRED OASBUD CASES ONLY
    # ============================================================
    all_case_names = benign_formation + malignant_formation
    all_case_names = list(dict.fromkeys(all_case_names))

    rf_cache = {}
    roi_cache = {}

    for item in all_case_names:
        case_num = int(item.split("_")[0])
        rf_num = int(item.split("_")[1])

        rf_name = f"rf{rf_num}"
        roi_name = f"roi{rf_num}"

        case_data = data[case_num - 1]

        rf = np.asarray(case_data[rf_name], dtype=np.float64)
        roi = np.asarray(case_data[roi_name]) > 0

        rf_cache[item] = rf
        roi_cache[item] = roi

    # ============================================================
    # PRELOAD AND NORMALIZE PAPER IMAGES
    # ============================================================
    paper_cache = {}

    for item in benign_formation:
        img_path = None
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            p = os.path.join(paper_benign_dir, item + ext)
            if os.path.exists(p):
                img_path = p
                break

        if img_path is None:
            raise FileNotFoundError(f"Paper benign image not found for {item}")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        S_ch = hsv[:, :, 1]
        V_ch = hsv[:, :, 2]

        mask = (S_ch > 60) & (V_ch > 40)

        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError(f"No colored ROI found in paper benign image: {item}")

        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        img = img[y1:y2 + 1, x1:x2 + 1]
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0

        hsv2 = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        mask2 = (hsv2[:, :, 1] > 60) & (hsv2[:, :, 2] > 40)

        img[~mask2] = 0
        img[:, :, 1] = 0

        mask3 = np.sum(img, axis=2) > 0.03
        for c in [0, 2]:
            vals = img[:, :, c][mask3]
            if vals.size > 0 and vals.max() > 0:
                img[:, :, c] = img[:, :, c] / vals.max()

        img[~mask3] = 0
        paper_cache[item] = img

    for item in malignant_formation:
        img_path = None
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            p = os.path.join(paper_malignant_dir, item + ext)
            if os.path.exists(p):
                img_path = p
                break

        if img_path is None:
            raise FileNotFoundError(f"Paper malignant image not found for {item}")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        S_ch = hsv[:, :, 1]
        V_ch = hsv[:, :, 2]

        mask = (S_ch > 60) & (V_ch > 40)

        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError(f"No colored ROI found in paper malignant image: {item}")

        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        img = img[y1:y2 + 1, x1:x2 + 1]
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0

        hsv2 = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        mask2 = (hsv2[:, :, 1] > 60) & (hsv2[:, :, 2] > 40)

        img[~mask2] = 0
        img[:, :, 1] = 0

        mask3 = np.sum(img, axis=2) > 0.03
        for c in [0, 2]:
            vals = img[:, :, c][mask3]
            if vals.size > 0 and vals.max() > 0:
                img[:, :, c] = img[:, :, c] / vals.max()

        img[~mask3] = 0
        paper_cache[item] = img

    # ============================================================
    # TIME AXIS
    # ============================================================
    t = np.linspace(-0.68125e-6, 0.68125e-6, Nker)

    # ============================================================
    # ALL COMBINATIONS
    # ============================================================
    combos = []
    for gh2_shift in shift_values:
        for gh8_shift in shift_values:
            combos.append((float(gh2_shift), float(gh8_shift)))

    total_combo = len(combos)
    print(f"Total combinations: {total_combo}")
    print(f"Using workers: {NUM_WORKERS}")

    rows = []
    completed = 0

    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        mp_context=ctx,
        initializer=init_worker,
        initargs=(rf_cache, roi_cache, paper_cache, benign_formation, malignant_formation, t, Fs, Nker, DR, out_size)
    ) as executor:

        future_to_combo = {}
        for combo in combos:
            future = executor.submit(evaluate_one_combination, combo)
            future_to_combo[future] = combo

        for future in as_completed(future_to_combo):
            combo = future_to_combo[future]
            completed += 1

            try:
                row = future.result()
                rows.append(row)
                print(f"Done {completed}/{total_combo} | GH2={combo[0]:.1f}, GH8={combo[1]:.1f} | overall_mean={row['overall_mean']:.3f}")
            except Exception as e:
                print(f"Failed {completed}/{total_combo} | GH2={combo[0]:.1f}, GH8={combo[1]:.1f} | Error: {e}")

            # save temp result every 20 finished combinations
            if completed % 20 == 0 and len(rows) > 0:
                temp_df = pd.DataFrame(rows)
                temp_df.to_csv(temp_csv_path, index=False)
                print(f"Temporary CSV saved: {temp_csv_path}")

    # ============================================================
    # SAVE FINAL CSV
    # ============================================================
    df = pd.DataFrame(rows)

    if "overall_mean" in df.columns:
        df = df.sort_values(by="overall_mean", ascending=False).reset_index(drop=True)

    df.to_csv(final_csv_path, index=False)

    print("\nDone.")
    print("Final CSV saved to:")
    print(final_csv_path)