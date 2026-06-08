import os
import numpy as np
import scipy.io
from scipy.signal import convolve, hilbert
from scipy.special import eval_hermite
from PIL import Image

from PyEMD import EEMD

import multiprocessing as mp
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor, as_completed


def make_gh_kernel(order: int, Fs: float, Nker: int = 256, dtype=np.float32) -> np.ndarray:
    a = np.linspace(-0.68125e-6, 0.68125e-6, Nker, dtype=np.float64)
    x = a * Fs
    kernel = eval_hermite(order, x) * np.exp(-(x**2))
    kernel *= np.hamming(Nker).astype(np.float64)

    norm = np.sqrt(np.sum(kernel**2))
    if norm > 0:
        kernel /= norm

    return kernel.astype(dtype)


def log_compress_normalize(env: np.ndarray, max_env: float, DR: float) -> np.ndarray:
    eps = np.finfo(np.float32).eps
    env = np.maximum(env, eps)

    max_env = max(float(max_env), float(eps))
    env_db = 20.0 * np.log10(env / max_env)
    env_db = np.maximum(env_db, -DR)

    return ((env_db + DR) / DR).astype(np.float32)


# ---------------------------
# Worker globals (each process)
# ---------------------------
_g = {}


def _init_worker(
    shm_name: str,
    shape,
    dtype_str: str,
    gh2: np.ndarray,
    gh8: np.ndarray,
    eemd_trials: int,
    eemd_noise_width: float,
    seed: int,
    imf_save_dir: str,           # NEW
):
    """Initializer called once per worker process."""
    shm = shared_memory.SharedMemory(name=shm_name)
    dtype = np.dtype(dtype_str)
    rf = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    eemd = EEMD()
    eemd.trials = int(eemd_trials)
    eemd.noise_width = float(eemd_noise_width)

    _g["shm"] = shm
    _g["rf"] = rf
    _g["gh2"] = gh2
    _g["gh8"] = gh8
    _g["eemd"] = eemd
    _g["seed"] = int(seed)
    _g["imf_save_dir"] = imf_save_dir  # NEW


def _process_one_column(col: int):
    """
    Worker task: process one A-line (column) -> IMF1 -> GH2/GH8 envelope
    ALSO saves IMF1 as col_<col>.npz to indicate progress.
    Returns: (col, e2(float32 vector), e8(float32 vector), max2, max8)
    """
    rf = _g["rf"]
    gh2 = _g["gh2"]
    gh8 = _g["gh8"]
    eemd = _g["eemd"]
    imf_save_dir = _g["imf_save_dir"]

    # Seed per column for reproducibility
    np.random.seed(_g["seed"] + col)

    signal = rf[:, col].astype(np.float64, copy=False)
    imfs = eemd.eemd(signal)
    if imfs.ndim == 1:
        imfs = imfs.reshape(1, -1)

    if imfs.shape[0] >= 1:
        imf1 = imfs[0, :].astype(np.float32, copy=False)
    else:
        imf1 = np.zeros(rf.shape[0], dtype=np.float32)

    # NEW: Save IMF1 to indicate this column is done
    # Using atomic-ish approach: write directly; collisions won't happen since filenames are unique per col.
    out_npz = os.path.join(imf_save_dir, f"col_{col}.npz")
    np.savez_compressed(out_npz, imf1=imf1)

    # Convolve + envelope
    c2 = convolve(imf1.astype(np.float64, copy=False), gh2, mode="same", method="auto")
    c8 = convolve(imf1.astype(np.float64, copy=False), gh8, mode="same", method="auto")

    e2 = np.abs(hilbert(c2)).astype(np.float32)
    e8 = np.abs(hilbert(c8)).astype(np.float32)

    return col, e2, e8, float(e2.max()), float(e8.max())


def rf_to_hscan_imf1_only_parallel(
    dataPath: str,
    case_index: int = 0,
    rf_field: str = "rf1",
    out_dir: str = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\IMF1_only_parallel",
    out_size: int = 299,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    eemd_trials: int = 20,
    eemd_noise_width: float = 0.2,
    seed: int = 123,
    max_workers: int = 8,
):
    os.makedirs(out_dir, exist_ok=True)

    # NEW: folder to save per-column IMF files
    imf_save_dir = os.path.join(out_dir, "imf1_cols")
    os.makedirs(imf_save_dir, exist_ok=True)

    # Load RF
    S = scipy.io.loadmat(dataPath, squeeze_me=True, struct_as_record=False)
    data = S["data"]
    rf = np.array(getattr(data[case_index], rf_field), dtype=np.float32)
    N_rows, N_cols = rf.shape
    print(f"Loaded RF: case={case_index}, field={rf_field}, shape={rf.shape}")

    gh2 = make_gh_kernel(order=2, Fs=Fs, Nker=Nker, dtype=np.float32)
    gh8 = make_gh_kernel(order=8, Fs=Fs, Nker=Nker, dtype=np.float32)

    # Shared memory for rf
    shm = shared_memory.SharedMemory(create=True, size=rf.nbytes)
    try:
        rf_sh = np.ndarray(rf.shape, dtype=rf.dtype, buffer=shm.buf)
        rf_sh[:] = rf[:]

        env2_img = np.zeros((N_rows, N_cols), dtype=np.float32)
        env8_img = np.zeros((N_rows, N_cols), dtype=np.float32)
        max_env2 = 0.0
        max_env8 = 0.0

        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(
                shm.name,
                rf.shape,
                str(rf.dtype),
                gh2,
                gh8,
                eemd_trials,
                eemd_noise_width,
                seed,
                imf_save_dir,      # NEW
            ),
        ) as ex:
            futures = [ex.submit(_process_one_column, col) for col in range(N_cols)]

            done = 0
            for fut in as_completed(futures):
                col, e2, e8, m2, m8 = fut.result()
                env2_img[:, col] = e2
                env8_img[:, col] = e8

                if m2 > max_env2:
                    max_env2 = m2
                if m8 > max_env8:
                    max_env8 = m8

                done += 1
                # You now have BOTH: file appears in imf1_cols/ AND main prints progress
                if done % 10 == 0 or done == N_cols:
                    print(f"[main] completed {done}/{N_cols} columns")

        # Log compression + dominant channel
        img2 = log_compress_normalize(env2_img, max_env2, DR=DR)
        img8 = log_compress_normalize(env8_img, max_env8, DR=DR)

        red_mask = img2 >= img8
        R = np.zeros_like(img2, dtype=np.float32)
        G = np.zeros_like(img2, dtype=np.float32)
        B = np.zeros_like(img2, dtype=np.float32)
        R[red_mask] = img2[red_mask]
        B[~red_mask] = img8[~red_mask]

        hscan = np.stack([R, G, B], axis=-1)

        base_name = f"case{case_index}_{rf_field}_IMF1"
        out_path = os.path.join(out_dir, f"{base_name}.png")

        hscan_u8 = (np.clip(hscan, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(hscan_u8, mode="RGB")
        pil_img = pil_img.resize((out_size, out_size), resample=Image.BILINEAR)
        pil_img.save(out_path)

        print(f"Saved H-scan: {out_path}")
        print(f"Per-column IMF1 files saved in: {imf_save_dir}")

    finally:
        shm.close()
        shm.unlink()


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    dataPath = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

    rf_to_hscan_imf1_only_parallel(
        dataPath=dataPath,
        case_index=0,
        rf_field="rf1",
        out_dir=r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\IMF1_only_parallel",
        out_size=299,
        Fs=40e6,
        DR=60.0,
        Nker=256,
        eemd_trials=5,
        eemd_noise_width=0.2,
        seed=123,
        max_workers=8,
    )
