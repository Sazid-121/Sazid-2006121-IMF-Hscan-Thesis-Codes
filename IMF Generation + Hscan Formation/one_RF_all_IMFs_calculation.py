# ============================
# (Optional) limit BLAS threads to reduce RAM spikes
# Put these BEFORE importing numpy/scipy in a fresh runtime if possible.
# ============================
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import numpy as np
import scipy.io
from PyEMD import EEMD

# ============================
# User settings
# ============================
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

CASE_INDEX = 0      # case 1 (Python indexing)
RF_FIELD = "rf1"    # field1 -> rf1
AXIS_ALINE = 0      # columns are A-lines => rf[:, col]

N_IMFS = 10
TRIALS = 20
TARGET_SNR_DB = 18.0

OUT_DIR = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\RF1_case0_all_IMFs\per_column_imfs"
FILE_PREFIX = f"oasbud_case{CASE_INDEX+1}_{RF_FIELD}"

BASE_SEED = 123         # set None to disable per-column seeding
SKIP_EXISTING = True    # if True, won't recompute if file already exists

# ============================
# Helpers
# ============================
def load_oasbud_rf(data_path: str, case_index: int, rf_field: str) -> np.ndarray:
    S = scipy.io.loadmat(data_path, squeeze_me=True, struct_as_record=False)
    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check OASBUD .mat structure.")
    data = S["data"]

    if case_index < 0 or case_index >= len(data):
        raise IndexError(f"case_index={case_index} out of range. Available: 0..{len(data)-1}")

    case_obj = data[case_index]
    if not hasattr(case_obj, rf_field):
        raise AttributeError(f"Case {case_index} has no field '{rf_field}'.")

    rf = np.array(getattr(case_obj, rf_field), dtype=np.float64)
    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D (rows, cols). Got shape {rf.shape}")

    return rf


def noise_width_from_target_snr_db(signal: np.ndarray, target_snr_db: float) -> float:
    """
    Choose noise_width so injected-noise SNR (power) ~= target_snr_db.

      Ps = mean(signal^2)
      sigma_noise = sqrt(Ps / 10^(SNR/10))

    PyEMD: sigma_noise = noise_width * ptp(signal)
      => noise_width = sigma_noise / ptp(signal)
    """
    eps = 1e-12
    s = signal.astype(np.float64, copy=False)

    Ps = float(np.mean(s * s))
    ptp = float(np.ptp(s))

    if Ps < eps or ptp < eps:
        return 0.0

    sigma_noise = np.sqrt(Ps / (10.0 ** (target_snr_db / 10.0)))
    return float(sigma_noise / (ptp + eps))


def implied_snr_db(signal: np.ndarray, noise_width: float) -> float:
    """
    Implied injected-noise SNR based on PyEMD noise definition:
      sigma_noise = noise_width * ptp(signal)
      Ps = mean(signal^2)
      SNR_dB = 10*log10(Ps / sigma_noise^2)
    """
    eps = 1e-12
    s = signal.astype(np.float64, copy=False)

    Ps = float(np.mean(s * s))
    ptp = float(np.ptp(s))
    sigma_noise = float(noise_width) * ptp
    Pn = sigma_noise * sigma_noise + eps

    if Ps < eps:
        return float("inf")
    return float(10.0 * np.log10((Ps + eps) / Pn))


def fix_imfs_shape(imfs_raw: np.ndarray, n_imfs: int, N: int) -> np.ndarray:
    """
    Return float32 array of shape (n_imfs, N).
    Pads missing IMFs with zeros, truncates extras.
    """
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
# Main: compute IMFs per column and save ONE FILE per column
# ============================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    rf = load_oasbud_rf(DATA_PATH, CASE_INDEX, RF_FIELD)
    N_rows, N_cols = rf.shape
    print(f"Loaded RF: case={CASE_INDEX+1}, field={RF_FIELD}, shape={rf.shape}")
    print("Assumption: each column is one A-line => rf[:, col]")

    if AXIS_ALINE != 0:
        raise ValueError("This script assumes AXIS_ALINE=0 (columns are A-lines).")

    # Create EEMD object once (lower overhead)
    eemd = EEMD()
    eemd.trials = int(TRIALS)

    # Try to disable parallelism if your PyEMD version supports it (reduces RAM spikes)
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

    for col in range(N_cols):
        out_path = os.path.join(OUT_DIR, f"{FILE_PREFIX}_col{col+1:04d}.npy")

        if SKIP_EXISTING and os.path.exists(out_path):
            print(f"[{col+1:4d}/{N_cols}] exists -> skip: {os.path.basename(out_path)}")
            continue

        signal = rf[:, col].astype(np.float64, copy=False)

        # Optional reproducibility: seed per column
        if BASE_SEED is not None:
            np.random.seed(int(BASE_SEED + col))

        # Set noise_width from target SNR for this column
        nw = noise_width_from_target_snr_db(signal, TARGET_SNR_DB)
        eemd.noise_width = float(nw)
        snr_used = implied_snr_db(signal, nw)

        # Run EEMD and save ONLY the IMFs for this column
        try:
            imfs_raw = eemd.eemd(signal)     # (k, N_rows) typically
            k_raw = imfs_raw.shape[0] if (hasattr(imfs_raw, "ndim") and imfs_raw.ndim > 1) else 1
        except Exception as e:
            print(f"[{col+1:4d}/{N_cols}] ERROR during EEMD: {e}  -> saving zeros")
            imfs_raw = None
            k_raw = 0

        imfs_fixed = fix_imfs_shape(imfs_raw, N_IMFS, N_rows)  # float32 (10, N_rows)
        np.save(out_path, imfs_fixed)

        print(
            f"[{col+1:4d}/{N_cols}] saved {os.path.basename(out_path)} | "
            f"noise_width={nw:.6g} | implied_SNR={snr_used:.2f} dB | raw_IMFs={k_raw}"
        )

        # Clear memory explicitly
        del imfs_fixed, imfs_raw
        gc.collect()

    print("\nDone. One .npy file per column saved in:")
    print(OUT_DIR)
    print("Each file contains: float32 array of shape (10, N_rows) = IMFs 1..10 for that A-line.")


if __name__ == "__main__":
    main()
