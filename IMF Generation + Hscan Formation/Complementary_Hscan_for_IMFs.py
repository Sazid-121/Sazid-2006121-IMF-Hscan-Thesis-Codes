# ============================================================
# Complementary H-scan from OASBUD:
#   RF_comp = RF_original - RF_recon(IMFs = [1,3,5])
#   Then build H-scan on RF_comp and save 299x299 PNGs as:
#       case_rfnum_class.png  e.g., 1_1_benign.png
#
# Notes:
# - Uses per-column IMF .npy files (shape: (n_imfs, N_rows)) saved previously.
# - Works for BOTH rf fields in OASBUD cases (e.g., rf1 and rf2) as provided by CSV.
# - Does NOT materialize RF_comp fully; it computes per-column, on-the-fly (RAM-friendly).
# - Multiprocessing: each worker caches loaded RFs (case, rf_field) locally.
# ============================================================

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
import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import convolve, hilbert
from scipy.special import eval_hermite
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import List, Dict, Any, Tuple, Optional

# ============================================================
# USER SETTINGS (easy to change)
# ============================================================

# 1) Choose IMF combinations to run (each combo uses 1-based IMF indices)
IMF_SELECTIONS = [
    [1, 2],
]

# 2) OASBUD .mat file (original RF comes from here)
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

# 3) Root folder where per-column IMF files are stored
#    Expect structure:
#      IMF_ROOT\caseXXX_rf1\oasbud_caseXXX_rf1_col0001.npy ... col0510.npy
#      IMF_ROOT\caseXXX_rf2\oasbud_caseXXX_rf2_col0001.npy ... col0510.npy
IMF_ROOT = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\OASBUD_IMFs_EEMD"

# 4) CSV mapping file (must include columns: case, rf_field, rf_num, class_label)
CSV_PATH = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\oasbud_case_rf_class.csv"

# 5) Output root: creates subfolders like Hscan_COMP_IMF_1_3_5 inside this
OUT_ROOT = r"D:\Thesis 2\Train the Model\HSCAN PROJECT\Selecting IMFs and Hscan"

# 6) Output image size
OUT_SIZE = 299

# 7) H-scan parameters
FS = 40e6
DR = 60.0
NKER = 256
N_COLS = 510  # fixed in OASBUD

# 8) Behavior
SKIP_EXISTING_IMAGES = True
SKIP_MISSING_COL_FILES = False

# 9) Optional subset of cases
CASES_TO_PROCESS = None  # e.g., set(range(1, 51))

# 10) Parallelism
MAX_WORKERS = 10
CHUNK_SIZE_RF_FIELDS = 20

# 11) Logging
VERBOSE_PER_IMAGE = True
SHOW_COL_PROGRESS = False  # keep False in multiprocessing


# ============================================================
# UTILITIES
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
            raise ValueError(f"Invalid combo {combo}. Use 1-based positive integers like [1,3,5].")


def make_gh_kernel(order: int, Fs: float, Nker: int = 256) -> np.ndarray:
    a = np.linspace(-0.68125e-6, 0.68125e-6, Nker, dtype=np.float64)
    x = a * Fs
    kernel = eval_hermite(order, x) * np.exp(-(x**2))
    kernel *= np.hamming(Nker).astype(np.float64)
    norm = np.sqrt(np.sum(kernel**2))
    if norm > 0:
        kernel /= norm
    return kernel.astype(np.float64)


def log_compress_normalize(env: np.ndarray, max_env: float, DR: float) -> np.ndarray:
    eps = np.finfo(np.float32).eps
    env = np.maximum(env, eps)

    max_env = max(max_env, float(eps))
    env_db = 20.0 * np.log10(env / max_env)
    env_db = np.maximum(env_db, -DR)

    return ((env_db + DR) / DR).astype(np.float32)


def load_oasbud_rf(data_path: str, case_index0: int, rf_field: str) -> np.ndarray:
    """
    Load RF array from OASBUD .mat.
    Returns rf as float64 array of shape (N_rows, N_cols).
    case_index0 is 0-based.
    """
    S = scipy.io.loadmat(data_path, squeeze_me=True, struct_as_record=False)
    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check OASBUD .mat structure.")
    data = S["data"]

    if case_index0 < 0 or case_index0 >= len(data):
        raise IndexError(f"case_index={case_index0} out of range. Available: 0..{len(data)-1}")

    case_obj = data[case_index0]
    if not hasattr(case_obj, rf_field):
        raise AttributeError(f"Case {case_index0+1} has no field '{rf_field}'.")

    rf = np.array(getattr(case_obj, rf_field), dtype=np.float64)
    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D (rows, cols). Got shape {rf.shape}")

    return rf


# ============================================================
# CORE: Build complementary H-scan directly (streaming per column)
# ============================================================

def build_complementary_hscan(
    data_path: str,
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
    skip_missing_cols: bool = False,
    show_col_progress: bool = False,
    rf_cache: Optional[dict] = None,  # worker-local cache
):
    """
    For one RF field (case, rf_field):
      RF_comp[:, col] = RF_original[:, col] - sum(IMF[k][:] for k in selected)
    Then build H-scan from RF_comp and save PNG.

    rf_cache: dict to reuse loaded RFs within a worker:
      key: (case_num_1based, rf_field) -> rf ndarray
    """
    if not selected_imfs_1based:
        raise ValueError("selected_imfs_1based cannot be empty.")

    # Load original RF (cache)
    key = (int(case_num_1based), str(rf_field))
    if rf_cache is not None and key in rf_cache:
        rf = rf_cache[key]
    else:
        rf = load_oasbud_rf(data_path, case_num_1based - 1, rf_field)
        if rf_cache is not None:
            rf_cache[key] = rf

    N_rows, N_cols_actual = rf.shape
    if n_cols != N_cols_actual:
        # Keep processing but be explicit
        n_cols = min(int(n_cols), int(N_cols_actual))

    # Prepare kernels
    gh2 = make_gh_kernel(order=2, Fs=Fs, Nker=Nker)
    gh8 = make_gh_kernel(order=8, Fs=Fs, Nker=Nker)

    # Validate IMF files exist and shape
    case_folder = os.path.join(imf_root, f"case{case_num_1based:03d}_{rf_field}")
    file_prefix = f"oasbud_case{case_num_1based:03d}_{rf_field}"

    first_path = os.path.join(case_folder, f"{file_prefix}_col{1:04d}.npy")
    if not os.path.exists(first_path):
        raise FileNotFoundError(f"Cannot find first column IMF file: {first_path}")

    first_imfs = np.load(first_path, mmap_mode="r")
    if first_imfs.ndim != 2:
        raise ValueError(f"Expected 2D (n_imfs, N_rows) in {first_path}, got {first_imfs.shape}")
    n_imfs_avail, N_rows_imf = first_imfs.shape
    if N_rows_imf != N_rows:
        raise ValueError(
            f"Row mismatch: original RF rows={N_rows}, IMF rows={N_rows_imf} in {first_path}"
        )

    selected_idx0 = [k - 1 for k in selected_imfs_1based]
    if any(k < 0 for k in selected_idx0):
        raise ValueError("IMF indices must be 1-based positive integers.")
    max_needed = max(selected_idx0)
    if n_imfs_avail <= max_needed:
        raise ValueError(
            f"{first_path} has only {n_imfs_avail} IMFs, but selection needs index {max_needed} (0-based)."
        )
    del first_imfs

    # Allocate envelopes for image
    env2_img = np.zeros((N_rows, n_cols), dtype=np.float32)
    env8_img = np.zeros((N_rows, n_cols), dtype=np.float32)
    max_env2 = 0.0
    max_env8 = 0.0

    # Stream per-column
    for col in range(1, n_cols + 1):
        col_path = os.path.join(case_folder, f"{file_prefix}_col{col:04d}.npy")

        if not os.path.exists(col_path):
            if skip_missing_cols:
                continue
            raise FileNotFoundError(f"Missing column IMF file: {col_path}")

        imfs_col = np.load(col_path, mmap_mode="r")
        if imfs_col.ndim != 2 or imfs_col.shape[1] != N_rows:
            raise ValueError(f"Shape mismatch in {col_path}: got {imfs_col.shape}, expected (*, {N_rows})")

        # recon = sum(IMFs selected)
        # comp = original - recon
        recon = np.zeros((N_rows,), dtype=np.float64)
        for idx0 in selected_idx0:
            recon += imfs_col[idx0, :].astype(np.float64, copy=False)

        comp = rf[:, col - 1].astype(np.float64, copy=False) - recon

        c2 = convolve(comp, gh2, mode="same", method="auto")
        c8 = convolve(comp, gh8, mode="same", method="auto")

        e2 = np.abs(hilbert(c2)).astype(np.float32)
        e8 = np.abs(hilbert(c8)).astype(np.float32)

        env2_img[:, col - 1] = e2
        env8_img[:, col - 1] = e8

        m2 = float(e2.max())
        m8 = float(e8.max())
        if m2 > max_env2:
            max_env2 = m2
        if m8 > max_env8:
            max_env8 = m8

        if show_col_progress and (col % 25 == 0 or col == n_cols):
            print(f"  processed {col}/{n_cols}", end="\r")

        # encourage release of memmaps/temps
        del imfs_col, recon, comp, c2, c8, e2, e8
        if col % 50 == 0:
            gc.collect()

    if show_col_progress:
        print("")

    # Log compress + normalize
    img2 = log_compress_normalize(env2_img, max_env2, DR=DR)
    img8 = log_compress_normalize(env8_img, max_env8, DR=DR)

    # Red/Blue assignment (same as your code)
    red_mask = img2 >= img8
    blue_mask = ~red_mask

    R = np.zeros_like(img2, dtype=np.float32)
    G = np.zeros_like(img2, dtype=np.float32)
    B = np.zeros_like(img2, dtype=np.float32)

    R[red_mask] = img2[red_mask]
    B[blue_mask] = img8[blue_mask]

    hscan = np.stack([R, G, B], axis=-1)

    # Save
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    hscan_u8 = (np.clip(hscan, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(hscan_u8, mode="RGB")
    pil_img = pil_img.resize((out_size, out_size), resample=Image.BILINEAR)
    pil_img.save(out_path)


# ============================================================
# PARALLEL WORKERS
# ============================================================

def _process_chunk(args: Tuple[List[Dict[str, Any]], List[int], str]) -> dict:
    """
    Worker processes a chunk for ONE IMF combo.
    args = (chunk_rows, imf_combo_1based, out_dir)
    """
    chunk_rows, imf_combo, out_dir = args

    made = 0
    skipped = 0
    failed = 0
    errors = []

    os.makedirs(out_dir, exist_ok=True)

    # Worker-local RF cache to avoid repeatedly loading MAT for same (case, rf_field)
    rf_cache: Dict[Tuple[int, str], np.ndarray] = {}

    for row in chunk_rows:
        try:
            case_num = int(row["case"])          # 1-based
            rf_field = str(row["rf_field"]).strip()  # e.g., "rf1" or "rf2"
            rf_num = int(row["rf_num"])
            class_label = _sanitize_label(row["class_label"])

            out_name = f"{case_num}_{rf_num}_{class_label}.png"
            out_path = os.path.join(out_dir, out_name)

            if SKIP_EXISTING_IMAGES and os.path.exists(out_path):
                skipped += 1
                continue

            if VERBOSE_PER_IMAGE:
                print(f"[PID {os.getpid()}] {os.path.basename(out_dir)} | case{case_num:03d} {rf_field} -> {out_name}")

            build_complementary_hscan(
                data_path=DATA_PATH,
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
                skip_missing_cols=SKIP_MISSING_COL_FILES,
                show_col_progress=SHOW_COL_PROGRESS,
                rf_cache=rf_cache,
            )

            made += 1

        except Exception as e:
            failed += 1
            errors.append(f"case={row.get('case')} rf_field={row.get('rf_field')} rf_num={row.get('rf_num')} : {e}")

    # release cache memory
    rf_cache.clear()
    gc.collect()

    return {"made": made, "skipped": skipped, "failed": failed, "errors": errors}


def _chunk_list(items: List[Dict[str, Any]], chunk_size: int):
    for i in range(0, len(items), chunk_size):
        yield items[i: i + chunk_size]


# ============================================================
# MAIN
# ============================================================

def main():
    _validate_imf_combos(IMF_SELECTIONS)

    df = pd.read_csv(CSV_PATH)
    required_cols = {"case", "rf_field", "rf_num", "class_label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Found: {list(df.columns)}")

    # Build row dicts once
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
    print(f"Total RF fields in CSV to process: {total_tasks}")
    print(f"Workers: {MAX_WORKERS} | Chunk size: {CHUNK_SIZE_RF_FIELDS}")
    print(f"IMF combinations: {IMF_SELECTIONS}")
    print(f"Complementary RF: RF_comp = RF_original - RF_sum(IMFs)")

    # Windows: use spawn explicitly
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")

    # Run combo by combo
    for combo in IMF_SELECTIONS:
        combo_folder = _combo_to_folder_name(combo)
        out_dir = os.path.join(OUT_ROOT, combo_folder)
        os.makedirs(out_dir, exist_ok=True)

        print("\n=================================================")
        print(f"RUNNING COMPLEMENTARY COMBO: {combo} -> {out_dir}")
        print("=================================================")

        chunks = list(_chunk_list(rows, CHUNK_SIZE_RF_FIELDS))
        futures = []

        made = skipped = failed = 0
        all_errors: List[str] = []

        with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
            for ch in chunks:
                futures.append(ex.submit(_process_chunk, (ch, combo, out_dir)))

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
            print("Some error messages (first 10):")
            for msg in all_errors[:10]:
                print(" -", msg)
        print("---------------------------------------------")

    print("\n✅ ALL COMBINATIONS DONE ✅")


if __name__ == "__main__":
    main()
