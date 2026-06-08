# ============================================================
# OASBUD: EEMD IMFs for a SUBSET of cases (for multi-device runs)
# Output folder structure (flat, as you requested):
#
#   OASBUD_IMFs_EEMD/
#     case001_rf1/  oasbud_case001_rf1_col0001.npy ...
#     case001_rf2/  ...
#     case002_rf1/  ...
#     case002_rf2/  ...
#
# Multi-device idea:
#   Device-1: CASE_START=0,  CASE_END=10
#   Device-2: CASE_START=10, CASE_END=20
#   ...
# (CASE_END is exclusive, like Python slicing.)
#
# Fast + RAM-safe: multiprocessing over COLUMN-CHUNKS using SharedMemory
# ============================================================

# ----------------------------
# (Optional) limit BLAS threads to reduce RAM spikes
# Put these BEFORE importing numpy/scipy in a fresh runtime if possible.
# ----------------------------
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import math
import numpy as np
import scipy.io
from PyEMD import EEMD

import multiprocessing as mp
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional, Tuple


# ============================
# User settings
# ============================
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

# ---- IMPORTANT: choose a case range for this device ----
CASE_START = 60     # inclusive
CASE_END   = 100    # exclusive  (0:10 => cases 0..9)

# OASBUD has 2 RF fields per case
RF_FIELDS = ["rf1", "rf2"]

N_IMFS = 10
TRIALS = 20
TARGET_SNR_DB = 18.0

OUT_ROOT = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\OASBUD_IMFs_EEMD"

BASE_SEED: Optional[int] = 123   # set None to disable per-column seeding
SKIP_EXISTING = True             # resume-friendly

# Speed knobs (you said you have 12 workers; use 8)
MAX_WORKERS = 8

# Columns per task. Larger => less overhead; smaller => better load-balance.
CHUNK_COLS = 16

# If True: load the .mat ONCE in the parent for speed (uses more RAM).
# If you hit RAM issues just from loading the MAT, set this to False.
LOAD_MAT_ONCE = True


# ============================
# MAT loading
# ============================
def load_oasbud_struct(data_path: str):
    S = scipy.io.loadmat(data_path, squeeze_me=True, struct_as_record=False)
    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check OASBUD .mat structure.")
    return S["data"]


def get_rf_from_data(data, case_index: int, rf_field: str) -> np.ndarray:
    if case_index < 0 or case_index >= len(data):
        raise IndexError(f"case_index={case_index} out of range. Available: 0..{len(data)-1}")

    case_obj = data[case_index]
    if not hasattr(case_obj, rf_field):
        raise AttributeError(f"Case {case_index} has no field '{rf_field}'.")

    rf = np.array(getattr(case_obj, rf_field), dtype=np.float64)
    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D (rows, cols). Got shape {rf.shape}")
    return rf


def load_single_rf(data_path: str, case_index: int, rf_field: str) -> np.ndarray:
    # RAM-safe fallback: load MAT each time (slower).
    data = load_oasbud_struct(data_path)
    return get_rf_from_data(data, case_index, rf_field)


# ============================
# EEMD helpers
# ============================
def noise_width_from_target_snr_db(signal: np.ndarray, target_snr_db: float) -> float:
    eps = 1e-12
    s = signal.astype(np.float64, copy=False)

    Ps = float(np.mean(s * s))
    ptp = float(np.ptp(s))

    if Ps < eps or ptp < eps:
        return 0.0

    sigma_noise = math.sqrt(Ps / (10.0 ** (target_snr_db / 10.0)))
    return float(sigma_noise / (ptp + eps))


def fix_imfs_shape(imfs_raw: Optional[np.ndarray], n_imfs: int, N: int) -> np.ndarray:
    out = np.zeros((n_imfs, N), dtype=np.float32)
    if imfs_raw is None:
        return out
    if imfs_raw.ndim == 1:
        imfs_raw = imfs_raw.reshape(1, -1)
    k = min(imfs_raw.shape[0], n_imfs)
    if k > 0:
        out[:k, :] = imfs_raw[:k, :].astype(np.float32, copy=False)
    return out


# ============================
# Worker globals + initializer
# ============================
_G_EEMD = None
_G_N_IMFS = None
_G_TARGET_SNR_DB = None

def _init_worker(trials: int, n_imfs: int, target_snr_db: float):
    global _G_EEMD, _G_N_IMFS, _G_TARGET_SNR_DB

    _G_N_IMFS = int(n_imfs)
    _G_TARGET_SNR_DB = float(target_snr_db)

    eemd = EEMD()
    eemd.trials = int(trials)

    # Avoid internal parallelism (RAM spikes)
    if hasattr(eemd, "parallel"):
        try:
            eemd.parallel = False
        except Exception:
            pass
    if hasattr(eemd, "processes"):
        try:
            eemd.processes = 1
        except Exception:
            pass

    _G_EEMD = eemd


def _process_col_chunk(
    shm_name: str,
    shape: Tuple[int, int],
    dtype_str: str,
    case_index: int,
    rf_field: str,
    col_start: int,
    col_end: int,
    out_dir: str,
    file_prefix: str,
    base_seed: Optional[int],
    skip_existing: bool,
) -> dict:
    global _G_EEMD, _G_N_IMFS, _G_TARGET_SNR_DB

    shm = shared_memory.SharedMemory(name=shm_name)
    rf = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf)

    n_rows = shape[0]
    saved = 0
    skipped = 0
    errors = 0

    try:
        for col in range(col_start, col_end):
            out_path = os.path.join(out_dir, f"{file_prefix}_col{col+1:04d}.npy")

            if skip_existing and os.path.exists(out_path):
                skipped += 1
                continue

            signal = rf[:, col]  # view (no copy)

            # reproducible per-column seed (unique across cases/fields/cols)
            if base_seed is not None:
                field_offset = 0 if rf_field == "rf1" else 10_000_000
                seed = int(base_seed + case_index * 100_000 + field_offset + col)
                np.random.seed(seed)

            nw = noise_width_from_target_snr_db(signal, _G_TARGET_SNR_DB)
            _G_EEMD.noise_width = float(nw)

            try:
                imfs_raw = _G_EEMD.eemd(signal)
            except Exception:
                imfs_raw = None
                errors += 1

            imfs_fixed = fix_imfs_shape(imfs_raw, _G_N_IMFS, n_rows)
            np.save(out_path, imfs_fixed)
            saved += 1

            del imfs_fixed, imfs_raw

    finally:
        shm.close()
        gc.collect()

    return {
        "case": case_index,
        "field": rf_field,
        "col_start": col_start,
        "col_end": col_end,
        "saved": saved,
        "skipped": skipped,
        "errors": errors,
    }


# ============================
# Folder + chunk utilities
# ============================
def make_out_dir(case_index: int, rf_field: str) -> Tuple[str, str]:
    # Flat folder: OUT_ROOT/case001_rf1/
    folder = os.path.join(OUT_ROOT, f"case{case_index+1:03d}_{rf_field}")
    os.makedirs(folder, exist_ok=True)

    file_prefix = f"oasbud_case{case_index+1:03d}_{rf_field}"
    return folder, file_prefix


def chunks(n_cols: int, chunk_cols: int):
    for s in range(0, n_cols, chunk_cols):
        yield s, min(s + chunk_cols, n_cols)


# ============================
# Main
# ============================
def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    print(f"DATA_PATH: {DATA_PATH}")
    print(f"OUT_ROOT : {OUT_ROOT}")
    print(f"Cases    : {CASE_START}:{CASE_END} (exclusive end)")
    print(f"Fields   : {RF_FIELDS}")
    print(f"Workers  : {MAX_WORKERS} | CHUNK_COLS: {CHUNK_COLS}")
    print(f"LOAD_MAT_ONCE: {LOAD_MAT_ONCE}")
    print("Assumption: each column is one A-line => rf[:, col]\n")

    # Windows needs spawn; Linux usually fork
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")

    # Load MAT once (fast) OR per-case (RAM-safe)
    data = None
    if LOAD_MAT_ONCE:
        data = load_oasbud_struct(DATA_PATH)
        max_case = len(data)
        if CASE_END > max_case:
            raise ValueError(f"CASE_END={CASE_END} exceeds available cases={max_case}")

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(TRIALS, N_IMFS, TARGET_SNR_DB),
    ) as ex:

        total_saved = total_skipped = total_errors = 0

        for case_index in range(CASE_START, CASE_END):
            for rf_field in RF_FIELDS:
                out_dir, file_prefix = make_out_dir(case_index, rf_field)
                print(f"\n=== case {case_index+1:03d} | {rf_field} ===")

                # Load RF (parent only)
                if LOAD_MAT_ONCE:
                    rf = get_rf_from_data(data, case_index, rf_field)
                else:
                    rf = load_single_rf(DATA_PATH, case_index, rf_field)

                n_rows, n_cols = rf.shape
                print(f"RF shape: {rf.shape}")

                # Shared memory for THIS (case, field)
                shm = shared_memory.SharedMemory(create=True, size=rf.nbytes)
                shm_arr = np.ndarray(rf.shape, dtype=rf.dtype, buffer=shm.buf)
                shm_arr[:] = rf  # copy to shared memory

                # free local rf ASAP
                del rf
                gc.collect()

                # Submit chunk jobs
                futures = []
                for s, e in chunks(n_cols, CHUNK_COLS):
                    futures.append(
                        ex.submit(
                            _process_col_chunk,
                            shm.name,
                            (n_rows, n_cols),
                            str(shm_arr.dtype),
                            case_index,
                            rf_field,
                            s,
                            e,
                            out_dir,
                            file_prefix,
                            BASE_SEED,
                            SKIP_EXISTING,
                        )
                    )

                # Collect results
                saved = skipped = errors = 0
                for fut in as_completed(futures):
                    res = fut.result()
                    saved += res["saved"]
                    skipped += res["skipped"]
                    errors += res["errors"]

                total_saved += saved
                total_skipped += skipped
                total_errors += errors

                # Cleanup shared memory
                shm_arr = None
                shm.close()
                shm.unlink()
                gc.collect()

                print(f"Done case {case_index+1:03d} {rf_field} | saved={saved} skipped={skipped} errors={errors}")

        print("\n============================")
        print("ALL DONE (this device range)")
        print(f"Cases processed: {CASE_START}:{CASE_END}")
        print(f"Total saved   : {total_saved}")
        print(f"Total skipped : {total_skipped}")
        print(f"Total errors  : {total_errors}")
        print("============================")


if __name__ == "__main__":
    main()
