import os

# ------------------------------------------------------------
# IMPORTANT (Windows / MKL/OpenBLAS oversubscription control)
# Put these BEFORE importing numpy/scipy in a fresh run.
# ------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import numpy as np
import pandas as pd
from scipy.signal import convolve, hilbert
from scipy.special import eval_hermite
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import List, Dict, Any, Tuple


# ============================================================
# USER SETTINGS
# ============================================================

# 1) Choose IMF combinations to run
# Each combo uses 1-based IMF indices
IMF_SELECTIONS = [
    [1, 3, 5]
]

# 2) Root folder where per-column IMF files are stored
IMF_ROOT = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\OASBUD_IMFs_EEMD"

# 3) CSV mapping file
CSV_PATH = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\oasbud_case_rf_class.csv"

# 4) Output root
OUT_ROOT = r"D:\Thesis 2\0 Final FIGHT\Hscan only with CCE\Datasets\New 1_3_5"

# 5) Output image size
OUT_SIZE = 299

# 6) H-scan parameters
FS = 40e6
DR = 60.0
NKER = 256
N_COLS = 510

# GH shift values aligned with the previous paper-matching full-RF H-scan code
GH2_SHIFT = 1.4
GH8_SHIFT = 1.4

# 7) Behavior
SKIP_EXISTING_IMAGES = True
SKIP_MISSING_COL_FILES = False

# 8) Optional subset
CASES_TO_PROCESS = None  # example: set(range(1, 51))

# 9) Parallelism
MAX_WORKERS = 10
CHUNK_SIZE_RF_FIELDS = 20

# 10) Logging
VERBOSE_PER_IMAGE = True
SHOW_COL_PROGRESS = False


# ============================================================
# HSCAN CORE
# ============================================================

def make_gh_kernel(
    order: int,
    Fs: float,
    Nker: int = 256,
    shift: float = 1.4
) -> np.ndarray:
    """
    Gaussian-Hermite kernel formation.

    This follows the aligned full-RF H-scan process:
    - GH shift is applied as x = shift * t * Fs
    - No Hamming window is used X
    - Kernel is energy-normalized
    """

    t = np.linspace(-0.68125e-6, 0.68125e-6, Nker, dtype=np.float64)

    x = shift * t * Fs

    kernel = eval_hermite(order, x) * np.exp(-(x ** 2))
    kernel = kernel * np.hamming(Nker)

    norm = np.sqrt(np.sum(kernel ** 2))
    if norm > 0:
        kernel = kernel / norm

    return kernel.astype(np.float64)


def _sanitize_label(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "", s)
    return s


def _combo_to_folder_name(combo_1based: List[int]) -> str:
    return "Hscan_IMF_" + "_".join(str(x) for x in combo_1based)


def build_hscan_from_imf_columns(
    imf_folder: str,
    file_prefix: str,
    selected_imfs_1based: List[int],
    out_path: str,
    n_cols: int = 510,
    out_size: int = 299,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    skip_missing_cols: bool = False,
    show_col_progress: bool = False,
):
    if not selected_imfs_1based:
        raise ValueError("selected_imfs_1based cannot be empty.")

    selected_idx0 = [k - 1 for k in selected_imfs_1based]

    if any(k < 0 for k in selected_idx0):
        raise ValueError("IMF indices must be 1-based positive integers.")

    first_path = os.path.join(imf_folder, f"{file_prefix}_col{1:04d}.npy")

    if not os.path.exists(first_path):
        raise FileNotFoundError(f"Cannot find first column file: {first_path}")

    first_imfs = np.load(first_path)

    if first_imfs.ndim != 2:
        raise ValueError(
            f"Expected 2D array with shape (n_imfs, N_rows) in {first_path}, "
            f"but got shape {first_imfs.shape}"
        )

    n_imfs_avail, N_rows = first_imfs.shape

    max_needed = max(selected_idx0)
    if n_imfs_avail <= max_needed:
        raise ValueError(
            f"{first_path} has only {n_imfs_avail} IMFs, "
            f"but selection needs IMF index {max_needed + 1}."
        )

    del first_imfs

    # ------------------------------------------------------------
    # GH2 and GH8 kernels
    # ------------------------------------------------------------
    gh2 = make_gh_kernel(
        order=2,
        Fs=Fs,
        Nker=Nker,
        shift=GH2_SHIFT
    )

    gh8 = make_gh_kernel(
        order=8,
        Fs=Fs,
        Nker=Nker,
        shift=GH8_SHIFT
    )

    env2_img = np.zeros((N_rows, n_cols), dtype=np.float32)
    env8_img = np.zeros((N_rows, n_cols), dtype=np.float32)

    max_env2 = 0.0
    max_env8 = 0.0

    # ------------------------------------------------------------
    # Reconstruct selected-IMF RF signal column by column
    # Then apply GH2/GH8 filtering and Hilbert envelope
    # ------------------------------------------------------------
    for col in range(1, n_cols + 1):

        col_path = os.path.join(imf_folder, f"{file_prefix}_col{col:04d}.npy")

        if not os.path.exists(col_path):
            if skip_missing_cols:
                continue
            raise FileNotFoundError(f"Missing column file: {col_path}")

        imfs_col = np.load(col_path)

        if imfs_col.ndim != 2 or imfs_col.shape[1] != N_rows:
            raise ValueError(
                f"Shape mismatch in {col_path}: got {imfs_col.shape}, "
                f"expected (*, {N_rows})"
            )

        recon = np.zeros((N_rows,), dtype=np.float64)

        for idx0 in selected_idx0:
            recon += imfs_col[idx0, :].astype(np.float64, copy=False)

        conv2 = convolve(recon, gh2, mode="same", method="auto")
        conv8 = convolve(recon, gh8, mode="same", method="auto")

        env2 = np.abs(hilbert(conv2)).astype(np.float32)
        env8 = np.abs(hilbert(conv8)).astype(np.float32)

        env2_img[:, col - 1] = env2
        env8_img[:, col - 1] = env8

        m2 = float(env2.max())
        m8 = float(env8.max())

        if m2 > max_env2:
            max_env2 = m2

        if m8 > max_env8:
            max_env8 = m8

        if show_col_progress and (col % 25 == 0 or col == n_cols):
            print(f"  processed {col}/{n_cols}", end="\r")

    if show_col_progress:
        print("")

    # ============================================================
    # FINAL H-SCAN FORMATION
    # ============================================================
    # Important:
    # We first normalize the raw GH2/GH8 envelopes.
    # Then we compare them to decide red/blue dominance.
    # Only after that, we use common-reference log compression.
    # ============================================================

    eps = 1e-12

    max_env2 = max(max_env2, eps)
    max_env8 = max(max_env8, eps)

    # ------------------------------------------------------------
    # Step 1: Normalize raw envelopes separately
    # ------------------------------------------------------------
    env2_norm = env2_img / max_env2
    env8_norm = env8_img / max_env8

    # ------------------------------------------------------------
    # Step 2: Red/blue dominance decision
    # GH2 dominant -> red
    # GH8 dominant -> blue
    # ------------------------------------------------------------
    red_mask = env2_norm >= env8_norm
    blue_mask = env2_norm < env8_norm

    # ------------------------------------------------------------
    # Step 3: Common-reference log compression
    # This preserves relative intensity between GH2 and GH8.
    # ------------------------------------------------------------
    common_ref = max(max_env2, max_env8, eps)

    env2_db = 20.0 * np.log10((env2_img + eps) / common_ref)
    env8_db = 20.0 * np.log10((env8_img + eps) / common_ref)

    env2_db = np.maximum(env2_db, -DR)
    env8_db = np.maximum(env8_db, -DR)

    img2 = ((env2_db + DR) / DR).astype(np.float32)
    img8 = ((env8_db + DR) / DR).astype(np.float32)

    # ------------------------------------------------------------
    # Step 4: RGB H-scan image
    # ------------------------------------------------------------
    R = np.zeros_like(img2, dtype=np.float32)
    G = np.zeros_like(img2, dtype=np.float32)
    B = np.zeros_like(img8, dtype=np.float32)

    R[red_mask] = img2[red_mask]
    B[blue_mask] = img8[blue_mask]

    hscan = np.stack([R, G, B], axis=-1)
    hscan = np.clip(hscan, 0.0, 1.0)

    # ------------------------------------------------------------
    # Save image
    # ------------------------------------------------------------
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    hscan_u8 = (hscan * 255.0).astype(np.uint8)

    pil_img = Image.fromarray(hscan_u8, mode="RGB")
    pil_img = pil_img.resize((out_size, out_size), resample=Image.BILINEAR)
    pil_img.save(out_path)


# ============================================================
# PARALLEL WORKERS
# ============================================================

def _process_chunk(args: Tuple[List[Dict[str, Any]], List[int], str]) -> dict:
    """
    Worker processes a chunk for one IMF combo.

    args = (chunk_rows, imf_combo_1based, out_dir)
    """

    chunk_rows, imf_combo, out_dir = args

    made = 0
    skipped = 0
    failed = 0
    errors = []

    os.makedirs(out_dir, exist_ok=True)

    for row in chunk_rows:
        try:
            case_num = int(row["case"])
            rf_field = str(row["rf_field"]).strip()
            rf_num = int(row["rf_num"])
            class_label = _sanitize_label(row["class_label"])

            case_folder = os.path.join(IMF_ROOT, f"case{case_num:03d}_{rf_field}")
            file_prefix = f"oasbud_case{case_num:03d}_{rf_field}"

            out_name = f"{case_num}_{rf_num}_{class_label}.png"
            out_path = os.path.join(out_dir, out_name)

            if SKIP_EXISTING_IMAGES and os.path.exists(out_path):
                skipped += 1
                continue

            if VERBOSE_PER_IMAGE:
                print(
                    f"[PID {os.getpid()}] "
                    f"{os.path.basename(out_dir)} | "
                    f"case{case_num:03d} {rf_field} -> {out_name}"
                )

            build_hscan_from_imf_columns(
                imf_folder=case_folder,
                file_prefix=file_prefix,
                selected_imfs_1based=imf_combo,
                out_path=out_path,
                n_cols=N_COLS,
                out_size=OUT_SIZE,
                Fs=FS,
                DR=DR,
                Nker=NKER,
                skip_missing_cols=SKIP_MISSING_COL_FILES,
                show_col_progress=SHOW_COL_PROGRESS,
            )

            made += 1

        except Exception as e:
            failed += 1
            errors.append(str(e))

    return {
        "made": made,
        "skipped": skipped,
        "failed": failed,
        "errors": errors
    }


def _chunk_list(items: List[Dict[str, Any]], chunk_size: int):
    for i in range(0, len(items), chunk_size):
        yield items[i: i + chunk_size]


def _validate_imf_combos(combos: List[List[int]]):
    if not combos:
        raise ValueError("IMF_SELECTIONS is empty.")

    for combo in combos:
        if not combo:
            raise ValueError("Empty IMF combo found in IMF_SELECTIONS.")

        if any((not isinstance(x, int)) or x < 1 for x in combo):
            raise ValueError(
                f"Invalid combo {combo}. "
                f"Use 1-based positive integers like [1, 2, 4]."
            )


# ============================================================
# MAIN
# ============================================================

def main():
    _validate_imf_combos(IMF_SELECTIONS)

    df = pd.read_csv(CSV_PATH)

    required_cols = {
        "case",
        "rf_field",
        "rf_num",
        "class_label"
    }

    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # ------------------------------------------------------------
    # Build rows once
    # ------------------------------------------------------------
    rows = []

    for _, r in df.iterrows():
        case_num = int(r["case"])

        if CASES_TO_PROCESS is not None and case_num not in CASES_TO_PROCESS:
            continue

        rows.append(
            {
                "case": int(r["case"]),
                "rf_field": str(r["rf_field"]),
                "rf_num": int(r["rf_num"]),
                "class_label": str(r["class_label"]),
            }
        )

    total_tasks = len(rows)

    print(f"Total RF fields in CSV to process: {total_tasks}")
    print(f"Workers: {MAX_WORKERS} | Chunk size: {CHUNK_SIZE_RF_FIELDS}")
    print(f"IMF combinations: {IMF_SELECTIONS}")
    print(f"DR: {DR}")
    print(f"GH2 shift: {GH2_SHIFT}")
    print(f"GH8 shift: {GH8_SHIFT}")

    # Windows: use spawn explicitly
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")

    # ------------------------------------------------------------
    # Run combo by combo
    # ------------------------------------------------------------
    for combo in IMF_SELECTIONS:

        combo_folder = _combo_to_folder_name(combo)
        out_dir = os.path.join(OUT_ROOT, combo_folder)

        os.makedirs(out_dir, exist_ok=True)

        print("\n=================================================")
        print(f"RUNNING COMBO: {combo}")
        print(f"OUTPUT FOLDER: {out_dir}")
        print("=================================================")

        chunks = list(_chunk_list(rows, CHUNK_SIZE_RF_FIELDS))
        futures = []

        made = 0
        skipped = 0
        failed = 0
        all_errors = []

        with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:

            for ch in chunks:
                futures.append(
                    ex.submit(
                        _process_chunk,
                        (ch, combo, out_dir)
                    )
                )

            for fut in as_completed(futures):
                res = fut.result()

                made += res["made"]
                skipped += res["skipped"]
                failed += res["failed"]
                all_errors.extend(res["errors"])

        print("\n----------------- COMBO DONE -----------------")
        print(f"Combo          : {combo}")
        print(f"Output folder  : {out_dir}")
        print(f"Images made    : {made}")
        print(f"Skipped exists : {skipped}")
        print(f"Failed         : {failed}")

        if failed > 0:
            print("Some error messages, first 10:")
            for msg in all_errors[:10]:
                print(" -", msg)

        print("---------------------------------------------")

    print("\n✅ ALL COMBINATIONS DONE ✅")


if __name__ == "__main__":
    main()