import os

# ------------------------------------------------------------
# IMPORTANT: put before importing numpy/scipy
# ------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from PIL import Image
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import List, Dict, Any, Tuple, Optional


# ============================================================
# USER SETTINGS
# ============================================================

# Root folder where IMF decomposed data are stored
IMF_ROOT = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\OASBUD_IMFs_EEMD"

# CSV mapping file
CSV_PATH = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\oasbud_case_rf_class.csv"

# Output root
OUT_ROOT = r"D:\Thesis 2\J Tasnim Apu paper code\My File\QUS image\Selected IMFs"

# Output folder for B-mode images
OUT_DIR = os.path.join(OUT_ROOT, "B_mode_from_EEMD_IMFs_1_3_5_50")

# Output image size
OUT_SIZE = 299

# Dynamic range for B-mode log compression
# If you want stronger contrast, try 50.0
# If you want same as your H-scan code, keep 60.0
DR = 50.0

# OASBUD usually has 510 scan lines
N_COLS = 510

# For true B-mode, use all IMFs to reconstruct the RF signal
# Keep this as None.
# Example: if you want B-mode from selected IMFs only, use [1, 3, 5]
SELECTED_IMFS_1BASED = [1,3,5]

# If residual is saved in the npz file, this will add it to the reconstructed RF
ADD_RESIDUAL_IF_AVAILABLE = True

SKIP_EXISTING_IMAGES = True
SKIP_MISSING_COL_FILES = False

# Optional subset
CASES_TO_PROCESS = None  # example: set(range(1, 51))

# Parallel processing
MAX_WORKERS = 8
CHUNK_SIZE_RF_FIELDS = 20

VERBOSE_PER_IMAGE = True


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _sanitize_label(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "", s)
    return s


def _normalize_rf_field(rf_field: str) -> str:
    rf_field = str(rf_field).strip().lower()

    if rf_field.startswith("rf"):
        return rf_field

    return "rf" + rf_field


def _selected_indices(selected_imfs_1based: Optional[List[int]], n_imfs: int):
    """
    Convert 1-based IMF indices to 0-based indices.
    If selected_imfs_1based is None, use all available IMFs.
    """

    if selected_imfs_1based is None:
        return list(range(n_imfs))

    selected_idx0 = [x - 1 for x in selected_imfs_1based]

    if any(i < 0 for i in selected_idx0):
        raise ValueError("IMF indices must be 1-based positive integers.")

    if max(selected_idx0) >= n_imfs:
        raise ValueError(
            f"Selected IMF index is out of range. "
            f"Available IMFs = {n_imfs}, selected = {selected_imfs_1based}"
        )

    return selected_idx0


def _make_case_folder_and_prefix(case_num: int, rf_field: str):
    rf_field = _normalize_rf_field(rf_field)

    case_folder = os.path.join(IMF_ROOT, f"case{case_num:03d}_{rf_field}")
    file_prefix = f"oasbud_case{case_num:03d}_{rf_field}"

    return case_folder, file_prefix


# ============================================================
# LOAD IMF DATA
# ============================================================

def _find_npz_file(case_folder: str, file_prefix: str):
    """
    Tries to find one npz file for an RF field.
    Supported examples:
        case001_rf1/oasbud_case001_rf1.npz
        case001_rf1/oasbud_case001_rf1_imfs.npz
        case001_rf1/imfs.npz
    """

    possible_paths = [
        os.path.join(case_folder, f"{file_prefix}.npz"),
        os.path.join(case_folder, f"{file_prefix}_imfs.npz"),
        os.path.join(case_folder, f"{file_prefix}_eemd.npz"),
        os.path.join(case_folder, "imfs.npz"),
        os.path.join(case_folder, "eemd_imfs.npz"),
    ]

    for p in possible_paths:
        if os.path.exists(p):
            return p

    # fallback: if exactly one npz exists inside the case folder
    if os.path.isdir(case_folder):
        npz_files = list(Path(case_folder).glob("*.npz"))
        if len(npz_files) == 1:
            return str(npz_files[0])

    return None


def _reconstruct_rf_from_3d_imfs(
    imfs: np.ndarray,
    selected_imfs_1based: Optional[List[int]] = None
):
    """
    Reconstruct RF from a 3D IMF array.

    Supported shapes:
        (n_imfs, rows, cols)
        (rows, cols, n_imfs)
        (cols, n_imfs, rows)
        etc.

    The code automatically detects the IMF axis as the small axis.
    """

    imfs = np.asarray(imfs, dtype=np.float64)

    if imfs.ndim != 3:
        raise ValueError(f"Expected 3D IMF array, got shape {imfs.shape}")

    # IMF axis is usually the small dimension
    candidate_axes = [ax for ax, size in enumerate(imfs.shape) if size <= 30]

    if len(candidate_axes) == 0:
        raise ValueError(
            f"Cannot detect IMF axis from shape {imfs.shape}. "
            f"One dimension should be the number of IMFs."
        )

    imf_axis = candidate_axes[0]

    # Move IMF axis to axis 0
    imfs = np.moveaxis(imfs, imf_axis, 0)

    n_imfs = imfs.shape[0]
    selected_idx0 = _selected_indices(selected_imfs_1based, n_imfs)

    rf = np.sum(imfs[selected_idx0, :, :], axis=0)

    # Make sure shape is [depth_samples, scan_lines]
    if rf.shape[0] == N_COLS and rf.shape[1] != N_COLS:
        rf = rf.T

    return rf


def _reconstruct_rf_from_npz(
    npz_path: str,
    selected_imfs_1based: Optional[List[int]] = None
):
    """
    Loads npz file and reconstructs RF.

    It supports:
    1. One 3D array containing all IMFs
    2. Many column arrays like col0001, col0002, ...
    3. Direct 2D RF array if already saved
    """

    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.files)

        # ----------------------------------------------------
        # Case 1: direct RF matrix exists
        # ----------------------------------------------------
        direct_rf_keys = [
            "rf",
            "RF",
            "raw_rf",
            "raw_RF",
            "rf_data",
            "RF_data",
            "reconstructed_rf",
        ]

        for key in direct_rf_keys:
            if key in keys:
                arr = np.asarray(data[key])
                if arr.ndim == 2:
                    rf = arr.astype(np.float64)
                    if rf.shape[0] == N_COLS and rf.shape[1] != N_COLS:
                        rf = rf.T
                    return rf

        # ----------------------------------------------------
        # Case 2: many columns are saved inside one npz
        # Example keys: col0001, col0002, ...
        # Each column shape: (n_imfs, N_rows)
        # ----------------------------------------------------
        col_keys = [k for k in keys if re.search(r"col\d+", k.lower())]

        if len(col_keys) > 0:
            col_keys = sorted(
                col_keys,
                key=lambda x: int(re.search(r"\d+", x).group())
            )

            first_col = np.asarray(data[col_keys[0]], dtype=np.float64)

            if first_col.ndim != 2:
                raise ValueError(
                    f"Column data should be 2D, got {first_col.shape} in {npz_path}"
                )

            n_imfs, n_rows = first_col.shape
            selected_idx0 = _selected_indices(selected_imfs_1based, n_imfs)

            rf = np.zeros((n_rows, len(col_keys)), dtype=np.float64)

            for col_idx, key in enumerate(col_keys):
                imfs_col = np.asarray(data[key], dtype=np.float64)

                if imfs_col.ndim != 2:
                    raise ValueError(
                        f"{key} should be 2D, got {imfs_col.shape} in {npz_path}"
                    )

                if imfs_col.shape[0] != n_imfs:
                    raise ValueError(
                        f"IMF count mismatch in {key}: got {imfs_col.shape[0]}, expected {n_imfs}"
                    )

                rf[:, col_idx] = np.sum(imfs_col[selected_idx0, :], axis=0)

            return rf

        # ----------------------------------------------------
        # Case 3: one 3D IMF array exists
        # ----------------------------------------------------
        preferred_imf_keys = [
            "imfs",
            "IMFs",
            "imf",
            "IMF",
            "eemd_imfs",
            "EEMD_IMFs",
            "decomposed",
            "data",
        ]

        selected_key = None

        for key in preferred_imf_keys:
            if key in keys:
                arr = np.asarray(data[key])
                if arr.ndim == 3:
                    selected_key = key
                    break

        if selected_key is None:
            for key in keys:
                arr = np.asarray(data[key])
                if arr.ndim == 3 and np.issubdtype(arr.dtype, np.number):
                    selected_key = key
                    break

        if selected_key is not None:
            imfs = np.asarray(data[selected_key], dtype=np.float64)
            rf = _reconstruct_rf_from_3d_imfs(
                imfs,
                selected_imfs_1based=selected_imfs_1BASED_SAFE(selected_imfs_1based)
            )

            # Add residual if available
            if ADD_RESIDUAL_IF_AVAILABLE:
                residual_keys = ["residual", "residue", "res", "trend"]

                for rkey in residual_keys:
                    if rkey in keys:
                        residual = np.asarray(data[rkey], dtype=np.float64)

                        if residual.ndim == 2 and residual.shape == rf.shape:
                            rf = rf + residual
                        elif residual.ndim == 2 and residual.T.shape == rf.shape:
                            rf = rf + residual.T

                        break

            return rf

        # ----------------------------------------------------
        # Case 4: fallback to first 2D numeric array
        # ----------------------------------------------------
        for key in keys:
            arr = np.asarray(data[key])
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
                print(f"Warning: using 2D array '{key}' from {npz_path}")
                rf = arr.astype(np.float64)

                if rf.shape[0] == N_COLS and rf.shape[1] != N_COLS:
                    rf = rf.T

                return rf

    raise ValueError(
        f"Could not find usable RF/IMF data inside npz file:\n{npz_path}"
    )


def selected_imfs_1BASED_SAFE(selected):
    """
    Small helper only to avoid accidental mutation.
    """
    if selected is None:
        return None
    return list(selected)


def _reconstruct_rf_from_column_npy_files(
    case_folder: str,
    file_prefix: str,
    selected_imfs_1based: Optional[List[int]] = None,
    n_cols: int = 510,
    skip_missing_cols: bool = False,
):
    """
    Fallback for your uploaded-code structure:
        case001_rf1/oasbud_case001_rf1_col0001.npy
        case001_rf1/oasbud_case001_rf1_col0002.npy
        ...
    Each file shape should be:
        (n_imfs, N_rows)
    """

    first_path = os.path.join(case_folder, f"{file_prefix}_col{1:04d}.npy")

    if not os.path.exists(first_path):
        raise FileNotFoundError(f"Cannot find first column file: {first_path}")

    first_imfs = np.load(first_path)

    if first_imfs.ndim != 2:
        raise ValueError(
            f"Expected 2D column IMF array in {first_path}, got {first_imfs.shape}"
        )

    n_imfs, n_rows = first_imfs.shape
    selected_idx0 = _selected_indices(selected_imfs_1based, n_imfs)

    rf = np.zeros((n_rows, n_cols), dtype=np.float64)

    for col in range(1, n_cols + 1):
        col_path = os.path.join(case_folder, f"{file_prefix}_col{col:04d}.npy")

        if not os.path.exists(col_path):
            if skip_missing_cols:
                continue
            raise FileNotFoundError(f"Missing column file: {col_path}")

        imfs_col = np.load(col_path).astype(np.float64)

        if imfs_col.ndim != 2:
            raise ValueError(
                f"Expected 2D column IMF array in {col_path}, got {imfs_col.shape}"
            )

        if imfs_col.shape[1] != n_rows:
            raise ValueError(
                f"Row mismatch in {col_path}: got {imfs_col.shape[1]}, expected {n_rows}"
            )

        rf[:, col - 1] = np.sum(imfs_col[selected_idx0, :], axis=0)

    return rf


def load_reconstructed_rf_from_imfs(
    case_num: int,
    rf_field: str,
    selected_imfs_1based: Optional[List[int]] = None
):
    """
    Main loader.

    First it tries npz files.
    If no npz file is found, it falls back to per-column npy files,
    exactly like your H-scan code structure.
    """

    case_folder, file_prefix = _make_case_folder_and_prefix(case_num, rf_field)

    if not os.path.isdir(case_folder):
        raise FileNotFoundError(f"Case folder not found: {case_folder}")

    npz_path = _find_npz_file(case_folder, file_prefix)

    if npz_path is not None:
        rf = _reconstruct_rf_from_npz(
            npz_path=npz_path,
            selected_imfs_1based=selected_imfs_1based
        )
        source = npz_path
    else:
        rf = _reconstruct_rf_from_column_npy_files(
            case_folder=case_folder,
            file_prefix=file_prefix,
            selected_imfs_1based=selected_imfs_1based,
            n_cols=N_COLS,
            skip_missing_cols=SKIP_MISSING_COL_FILES
        )
        source = case_folder

    if rf.ndim != 2:
        raise ValueError(f"Reconstructed RF must be 2D. Got shape {rf.shape}")

    # Final orientation check: [depth, scan_lines]
    if rf.shape[0] == N_COLS and rf.shape[1] != N_COLS:
        rf = rf.T

    return rf, source


# ============================================================
# B-MODE CONVERSION
# ============================================================

def rf_to_bmode_gray(rf: np.ndarray, DR: float = 60.0):
    """
    Convert RF signal to grayscale B-mode.

    Steps:
    1. Hilbert transform along depth axis
    2. Envelope detection
    3. Log compression
    4. Clip dynamic range
    5. Normalize to uint8 grayscale
    """

    rf = np.asarray(rf, dtype=np.float64)

    eps = np.finfo(np.float32).eps

    envelope = np.abs(hilbert(rf, axis=0))
    max_env = float(np.max(envelope))
    max_env = max(max_env, float(eps))

    bmode_db = 20.0 * np.log10((envelope + eps) / max_env)
    bmode_db = np.maximum(bmode_db, -DR)

    bmode_norm = (bmode_db + DR) / DR
    bmode_norm = np.clip(bmode_norm, 0.0, 1.0)

    bmode_u8 = (bmode_norm * 255.0).astype(np.uint8)

    return bmode_u8


def save_bmode_image(bmode_u8: np.ndarray, out_path: str, out_size: int = 299):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    img = Image.fromarray(bmode_u8, mode="L")
    img = img.resize((out_size, out_size), resample=Image.BILINEAR)
    img.save(out_path)


# ============================================================
# WORKER
# ============================================================

def _process_chunk(chunk_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    made = 0
    skipped = 0
    failed = 0
    errors = []

    os.makedirs(OUT_DIR, exist_ok=True)

    for row in chunk_rows:
        try:
            case_num = int(row["case"])
            rf_field = _normalize_rf_field(row["rf_field"])
            rf_num = int(row["rf_num"])
            class_label = _sanitize_label(row["class_label"])

            out_name = f"{case_num}_{rf_num}_{class_label}.png"
            out_path = os.path.join(OUT_DIR, out_name)

            if SKIP_EXISTING_IMAGES and os.path.exists(out_path):
                skipped += 1
                continue

            if VERBOSE_PER_IMAGE:
                print(
                    f"[PID {os.getpid()}] "
                    f"case{case_num:03d} {rf_field} -> {out_name}"
                )

            rf, source = load_reconstructed_rf_from_imfs(
                case_num=case_num,
                rf_field=rf_field,
                selected_imfs_1based=SELECTED_IMFS_1BASED
            )

            bmode_u8 = rf_to_bmode_gray(rf, DR=DR)

            save_bmode_image(
                bmode_u8=bmode_u8,
                out_path=out_path,
                out_size=OUT_SIZE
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
        yield items[i:i + chunk_size]


# ============================================================
# MAIN
# ============================================================

def main():
    df = pd.read_csv(CSV_PATH)

    required_cols = {"case", "rf_field", "rf_num", "class_label"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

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

    print("==============================================")
    print("B-mode generation from EEMD IMF data")
    print("==============================================")
    print(f"Total RF fields to process : {len(rows)}")
    print(f"IMF root                   : {IMF_ROOT}")
    print(f"CSV path                   : {CSV_PATH}")
    print(f"Output folder              : {OUT_DIR}")
    print(f"Output size                : {OUT_SIZE} x {OUT_SIZE}")
    print(f"Dynamic range              : {DR} dB")
    print(f"Selected IMFs              : {SELECTED_IMFS_1BASED}")
    print(f"Workers                    : {MAX_WORKERS}")
    print("==============================================")

    os.makedirs(OUT_DIR, exist_ok=True)

    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")

    chunks = list(_chunk_list(rows, CHUNK_SIZE_RF_FIELDS))

    made = 0
    skipped = 0
    failed = 0
    all_errors = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        futures = [ex.submit(_process_chunk, ch) for ch in chunks]

        for fut in as_completed(futures):
            res = fut.result()

            made += res["made"]
            skipped += res["skipped"]
            failed += res["failed"]
            all_errors.extend(res["errors"])

    print("\n================ DONE ================")
    print(f"Images made      : {made}")
    print(f"Skipped existing : {skipped}")
    print(f"Failed           : {failed}")
    print(f"Output folder    : {OUT_DIR}")

    if failed > 0:
        print("\nFirst 20 errors:")
        for err in all_errors[:20]:
            print(" -", err)

    print("======================================")


if __name__ == "__main__":
    main()