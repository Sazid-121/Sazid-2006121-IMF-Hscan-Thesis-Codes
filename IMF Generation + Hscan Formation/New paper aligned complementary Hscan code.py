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
import gc
import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import hilbert
from scipy.ndimage import convolve1d
from scipy.special import eval_hermite
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import List, Dict, Any, Tuple


# ============================================================
# USER SETTINGS
# ============================================================

# 1) Choose IMF combinations to remove from full RF
# Example:
# RF_comp = RF_original - sum(IMF 1, IMF 3, IMF 5)
IMF_SELECTIONS = [
    [1, 2]
]

# 2) OASBUD .mat file
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

# 3) Root folder where per-column IMF files are stored
IMF_ROOT = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\OASBUD_IMFs_EEMD"

# 4) CSV mapping file
CSV_PATH = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\oasbud_case_rf_class.csv"

# 5) Output root
OUT_ROOT = r"D:\Thesis 2\0 Final FIGHT\Hscan only with CCE\Datasets\Hscan_COMP_IMF_1_2"

# 6) Output image size
OUT_SIZE = 299

# 7) H-scan parameters
FS = 40e6
NKER = 256
DR = 60.0
N_COLS = 510

# Same GH shift values as the aligned full-RF H-scan code
GH2_SHIFT = 1.4
GH8_SHIFT = 1.4

# 8) Behavior
# Set False if you already created wrong images and want to overwrite them.
SKIP_EXISTING_IMAGES = True
SKIP_MISSING_COL_FILES = False

# 9) Optional subset
CASES_TO_PROCESS = None
# Example:
# CASES_TO_PROCESS = set(range(1, 51))

# 10) Parallelism
MAX_WORKERS = 10
CHUNK_SIZE_RF_FIELDS = 20

# 11) Logging
VERBOSE_PER_IMAGE = True
SHOW_COL_PROGRESS = False


# ============================================================
# BASIC UTILITIES
# ============================================================

def _sanitize_label(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "", s)
    return s


def _combo_to_folder_name(combo_1based: List[int]) -> str:
    return "Hscan_COMP_IMF_" + "_".join(str(x) for x in combo_1based)


def _validate_imf_combos(combos: List[List[int]]):
    if not combos:
        raise ValueError("IMF_SELECTIONS is empty.")

    for combo in combos:
        if not combo:
            raise ValueError("Empty IMF combo found in IMF_SELECTIONS.")

        if any((not isinstance(x, int)) or x < 1 for x in combo):
            raise ValueError(
                f"Invalid combo {combo}. "
                f"Use 1-based positive IMF indices like [1, 3, 5]."
            )


def make_gh_kernel(
    order: int,
    Fs: float,
    Nker: int,
    shift: float
) -> np.ndarray:
    """
    Same GH kernel formation process as the first full-RF H-scan code.

    Uses:
    - shifted Gaussian-Hermite kernel
    - Hamming window
    - energy normalization
    """

    t = np.linspace(-0.68125e-6, 0.68125e-6, Nker, dtype=np.float64)

    x = shift * t * Fs

    gh = eval_hermite(order, x) * np.exp(-(x ** 2))

    # Hamming window, same as first code
    gh = gh * np.hamming(Nker)

    # Energy normalization
    gh = gh / np.sqrt(np.sum(gh ** 2) + 1e-12)

    return gh.astype(np.float64)


# ============================================================
# OASBUD LOADING
# ============================================================

def load_oasbud_data(data_path: str):
    """
    Load OASBUD .mat file once inside each worker.

    Expected:
        S["data"]
    """

    S = loadmat(data_path, simplify_cells=True)

    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file.")

    return S["data"]


def get_rf_from_loaded_data(
    data,
    case_num_1based: int,
    rf_field: str
) -> np.ndarray:
    """
    Get original RF from loaded OASBUD data.

    case_num_1based:
        1, 2, 3, ...

    rf_field:
        "rf1" or "rf2"
    """

    case_index0 = case_num_1based - 1

    if case_index0 < 0 or case_index0 >= len(data):
        raise IndexError(
            f"case_num={case_num_1based} out of range. "
            f"Available cases: 1 to {len(data)}"
        )

    case_data = data[case_index0]

    if isinstance(case_data, dict):
        if rf_field not in case_data:
            raise KeyError(f"Case {case_num_1based} has no field {rf_field}")
        rf = np.asarray(case_data[rf_field], dtype=np.float64)

    else:
        if not hasattr(case_data, rf_field):
            raise AttributeError(f"Case {case_num_1based} has no field {rf_field}")
        rf = np.asarray(getattr(case_data, rf_field), dtype=np.float64)

    if rf.ndim != 2:
        raise ValueError(
            f"Expected RF to be 2D for case {case_num_1based}, {rf_field}. "
            f"Got shape {rf.shape}"
        )

    return rf


# ============================================================
# COMPLEMENTARY RF RECONSTRUCTION
# ============================================================

def build_complementary_rf(
    original_rf: np.ndarray,
    imf_folder: str,
    file_prefix: str,
    selected_imfs_1based: List[int],
    n_cols: int = 510,
    skip_missing_cols: bool = False,
    show_col_progress: bool = False,
) -> np.ndarray:
    """
    Build complementary RF:

        RF_comp = RF_original - sum(selected IMFs)

    The IMF files are loaded column by column.

    Expected IMF file shape:
        (n_imfs, n_rows)

    Output:
        rf_comp shape = (n_rows, n_cols)
    """

    if not selected_imfs_1based:
        raise ValueError("selected_imfs_1based cannot be empty.")

    selected_idx0 = [idx - 1 for idx in selected_imfs_1based]

    if any(idx < 0 for idx in selected_idx0):
        raise ValueError("IMF indices must be 1-based positive integers.")

    n_rows_rf, n_cols_rf = original_rf.shape
    n_cols = min(int(n_cols), int(n_cols_rf))

    first_path = os.path.join(imf_folder, f"{file_prefix}_col{1:04d}.npy")

    if not os.path.exists(first_path):
        raise FileNotFoundError(f"Cannot find first IMF column file: {first_path}")

    first_imfs = np.load(first_path, mmap_mode="r")

    if first_imfs.ndim != 2:
        raise ValueError(
            f"Expected 2D IMF array with shape (n_imfs, n_rows). "
            f"Got {first_imfs.shape} in {first_path}"
        )

    n_imfs_available, n_rows_imf = first_imfs.shape

    if n_rows_imf != n_rows_rf:
        raise ValueError(
            f"Row mismatch in {first_path}. "
            f"Original RF rows = {n_rows_rf}, IMF rows = {n_rows_imf}"
        )

    max_needed_idx0 = max(selected_idx0)

    if max_needed_idx0 >= n_imfs_available:
        raise ValueError(
            f"{first_path} has only {n_imfs_available} IMFs, "
            f"but selection {selected_imfs_1based} needs IMF {max_needed_idx0 + 1}."
        )

    del first_imfs

    # Start from full original RF
    rf_comp = original_rf[:, :n_cols].astype(np.float64, copy=True)

    for col in range(1, n_cols + 1):

        col_path = os.path.join(imf_folder, f"{file_prefix}_col{col:04d}.npy")

        if not os.path.exists(col_path):
            if skip_missing_cols:
                continue
            raise FileNotFoundError(f"Missing IMF column file: {col_path}")

        imfs_col = np.load(col_path, mmap_mode="r")

        if imfs_col.ndim != 2:
            raise ValueError(
                f"Expected 2D IMF array in {col_path}, got {imfs_col.shape}"
            )

        if imfs_col.shape[1] != n_rows_rf:
            raise ValueError(
                f"Row mismatch in {col_path}. "
                f"Expected {n_rows_rf}, got {imfs_col.shape[1]}"
            )

        if max_needed_idx0 >= imfs_col.shape[0]:
            raise ValueError(
                f"{col_path} has only {imfs_col.shape[0]} IMFs, "
                f"but selection {selected_imfs_1based} needs IMF {max_needed_idx0 + 1}."
            )

        selected_sum = np.sum(
            imfs_col[selected_idx0, :],
            axis=0
        ).astype(np.float64)

        # RF_comp = Full RF - selected IMF sum
        rf_comp[:, col - 1] = rf_comp[:, col - 1] - selected_sum

        if show_col_progress and (col % 25 == 0 or col == n_cols):
            print(f"  complementary RF column {col}/{n_cols}", end="\r")

        del imfs_col, selected_sum

        if col % 50 == 0:
            gc.collect()

    if show_col_progress:
        print("")

    return rf_comp


# ============================================================
# H-SCAN FORMATION
# ============================================================

def build_hscan_from_rf(
    rf: np.ndarray,
    out_path: str,
    out_size: int = 299,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    gh2_shift: float = 1.4,
    gh8_shift: float = 1.4,
):
    """
    H-scan formation exactly following the first full-RF H-scan process:

    1. GH2 and GH8 filtering along axial direction.
    2. Hilbert envelope.
    3. Normalize GH2 and GH8 envelopes separately.
    4. Compare normalized envelopes.
    5. Log compression.
    6. GH2 dominant -> Red.
    7. GH8 dominant -> Blue.
    8. Green = 0.
    """

    rf = np.asarray(rf, dtype=np.float64)

    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D. Got shape {rf.shape}")

    # --------------------------------------------------------
    # Create GH kernels
    # --------------------------------------------------------
    gh2 = make_gh_kernel(
        order=2,
        Fs=Fs,
        Nker=Nker,
        shift=gh2_shift
    )

    gh8 = make_gh_kernel(
        order=8,
        Fs=Fs,
        Nker=Nker,
        shift=gh8_shift
    )

    # --------------------------------------------------------
    # GH filtering along axial direction
    # Same as first code: axis=0, mode="reflect"
    # --------------------------------------------------------
    conv2 = convolve1d(rf, gh2, axis=0, mode="reflect")
    conv8 = convolve1d(rf, gh8, axis=0, mode="reflect")

    # --------------------------------------------------------
    # Hilbert envelope
    # --------------------------------------------------------
    env2 = np.abs(hilbert(conv2, axis=0))
    env8 = np.abs(hilbert(conv8, axis=0))

    eps = 1e-12

    # --------------------------------------------------------
    # Normalize first, then compare
    # This is the important corrected part.
    # --------------------------------------------------------
    env2_norm = env2 / (np.max(env2) + eps)
    env8_norm = env8 / (np.max(env8) + eps)

    red_mask = env2_norm >= env8_norm
    blue_mask = env8_norm > env2_norm

    # --------------------------------------------------------
    # Log compression using normalized envelopes
    # --------------------------------------------------------
    env2_db = 20.0 * np.log10(env2_norm + eps)
    env8_db = 20.0 * np.log10(env8_norm + eps)

    env2_db = np.maximum(env2_db, -DR)
    env8_db = np.maximum(env8_db, -DR)

    img2 = (env2_db + DR) / DR
    img8 = (env8_db + DR) / DR

    img2 = img2.astype(np.float32)
    img8 = img8.astype(np.float32)

    # --------------------------------------------------------
    # RGB H-scan
    # GH2 -> Red
    # GH8 -> Blue
    # Green = 0
    # --------------------------------------------------------
    R = np.zeros_like(img2, dtype=np.float32)
    G = np.zeros_like(img2, dtype=np.float32)
    B = np.zeros_like(img8, dtype=np.float32)

    R[red_mask] = img2[red_mask]
    B[blue_mask] = img8[blue_mask]

    hscan = np.stack([R, G, B], axis=-1)
    hscan = np.clip(hscan, 0.0, 1.0)

    # --------------------------------------------------------
    # Resize to 299x299
    # --------------------------------------------------------
    hscan_299 = cv2.resize(
        hscan,
        (out_size, out_size),
        interpolation=cv2.INTER_LINEAR
    )

    # --------------------------------------------------------
    # Save with OpenCV
    # Convert RGB to BGR before saving
    # --------------------------------------------------------
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    hscan_uint8 = (hscan_299 * 255.0).astype(np.uint8)
    hscan_bgr = cv2.cvtColor(hscan_uint8, cv2.COLOR_RGB2BGR)

    ok = cv2.imwrite(out_path, hscan_bgr)

    if not ok:
        raise IOError(f"Failed to save image: {out_path}")


def build_complementary_hscan_image(
    data,
    case_num_1based: int,
    rf_field: str,
    imf_root: str,
    selected_imfs_1based: List[int],
    out_path: str,
    n_cols: int = 510,
    out_size: int = 299,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    gh2_shift: float = 1.4,
    gh8_shift: float = 1.4,
    skip_missing_cols: bool = False,
    show_col_progress: bool = False,
):
    """
    Full process for one image:

        Full RF
            - selected IMF sum
        = complementary RF

        Then H-scan is formed using the same process as the first code.
    """

    original_rf = get_rf_from_loaded_data(
        data=data,
        case_num_1based=case_num_1based,
        rf_field=rf_field
    )

    case_folder = os.path.join(
        imf_root,
        f"case{case_num_1based:03d}_{rf_field}"
    )

    file_prefix = f"oasbud_case{case_num_1based:03d}_{rf_field}"

    rf_comp = build_complementary_rf(
        original_rf=original_rf,
        imf_folder=case_folder,
        file_prefix=file_prefix,
        selected_imfs_1based=selected_imfs_1based,
        n_cols=n_cols,
        skip_missing_cols=skip_missing_cols,
        show_col_progress=show_col_progress,
    )

    build_hscan_from_rf(
        rf=rf_comp,
        out_path=out_path,
        out_size=out_size,
        Fs=Fs,
        DR=DR,
        Nker=Nker,
        gh2_shift=gh2_shift,
        gh8_shift=gh8_shift,
    )

    del original_rf, rf_comp
    gc.collect()


# ============================================================
# PARALLEL WORKERS
# ============================================================

def _process_chunk(args: Tuple[List[Dict[str, Any]], List[int], str]) -> dict:
    """
    Worker processes a chunk for one IMF combo.
    """

    chunk_rows, imf_combo, out_dir = args

    made = 0
    skipped = 0
    failed = 0
    errors = []

    os.makedirs(out_dir, exist_ok=True)

    # Load OASBUD data once per worker
    data = load_oasbud_data(DATA_PATH)

    for row in chunk_rows:
        try:
            case_num = int(row["case"])
            rf_field = str(row["rf_field"]).strip()
            rf_num = int(row["rf_num"])
            class_label = _sanitize_label(row["class_label"])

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

            build_complementary_hscan_image(
                data=data,
                case_num_1based=case_num,
                rf_field=rf_field,
                imf_root=IMF_ROOT,
                selected_imfs_1based=imf_combo,
                out_path=out_path,
                n_cols=N_COLS,
                out_size=OUT_SIZE,
                Fs=FS,
                DR=DR,
                Nker=NKER,
                gh2_shift=GH2_SHIFT,
                gh8_shift=GH8_SHIFT,
                skip_missing_cols=SKIP_MISSING_COL_FILES,
                show_col_progress=SHOW_COL_PROGRESS,
            )

            made += 1

        except Exception as e:
            failed += 1
            errors.append(
                f"case={row.get('case')}, "
                f"rf_field={row.get('rf_field')}, "
                f"rf_num={row.get('rf_num')}, "
                f"combo={imf_combo}, "
                f"error={repr(e)}"
            )

    del data
    gc.collect()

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

    rows: List[Dict[str, Any]] = []

    for _, r in df.iterrows():
        case_num = int(r["case"])

        if CASES_TO_PROCESS is not None and case_num not in CASES_TO_PROCESS:
            continue

        rows.append(
            {
                "case": int(r["case"]),
                "rf_field": str(r["rf_field"]).strip(),
                "rf_num": int(r["rf_num"]),
                "class_label": str(r["class_label"]),
            }
        )

    total_tasks = len(rows)

    print("=================================================")
    print("COMPLEMENTARY / REST-IMF H-SCAN GENERATION")
    print("=================================================")
    print(f"Total RF fields to process : {total_tasks}")
    print(f"IMF selections removed     : {IMF_SELECTIONS}")
    print("Complementary RF formula   : Full RF - sum(selected IMFs)")
    print(f"FS                         : {FS}")
    print(f"NKER                       : {NKER}")
    print(f"DR                         : {DR}")
    print(f"GH2 shift                  : {GH2_SHIFT}")
    print(f"GH8 shift                  : {GH8_SHIFT}")
    print(f"Output size                : {OUT_SIZE} x {OUT_SIZE}")
    print(f"Workers                    : {MAX_WORKERS}")
    print(f"Chunk size                 : {CHUNK_SIZE_RF_FIELDS}")
    print(f"Skip existing images       : {SKIP_EXISTING_IMAGES}")
    print("=================================================")

    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")

    for combo in IMF_SELECTIONS:
        combo_folder = _combo_to_folder_name(combo)
        out_dir = os.path.join(OUT_ROOT, combo_folder)

        os.makedirs(out_dir, exist_ok=True)

        print("\n=================================================")
        print(f"RUNNING COMPLEMENTARY COMBO : {combo}")
        print(f"OUTPUT FOLDER               : {out_dir}")
        print("=================================================")

        chunks = list(_chunk_list(rows, CHUNK_SIZE_RF_FIELDS))

        made = 0
        skipped = 0
        failed = 0
        all_errors = []

        with ProcessPoolExecutor(
            max_workers=MAX_WORKERS,
            mp_context=ctx
        ) as ex:

            futures = [
                ex.submit(_process_chunk, (chunk, combo, out_dir))
                for chunk in chunks
            ]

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
            print("\nSome error messages, first 10:")
            for msg in all_errors[:10]:
                print(" -", msg)

        print("----------------------------------------------")

    print("\n✅ ALL COMPLEMENTARY H-SCAN IMAGES DONE ✅")


if __name__ == "__main__":
    main()