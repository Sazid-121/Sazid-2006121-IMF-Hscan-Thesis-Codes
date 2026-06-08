"""
Mode-decomposition test script (OASBUD .mat)

What it does:
1) Loads one RF frame from OASBUD: case_index + rf_field (rf[:, col] is one A-line).
2) Lets you pick ANY column via COL_IDX.
3) Uses TARGET_SNR_DB + TRIALS to set EEMD noise level (via PyEMD's noise_width).
4) Computes EXACTLY N_IMFS (=10) IMFs (pads missing IMFs with zeros).
5) Plots:
   - IMFs (time-domain) in subplots
   - FFT magnitude of each IMF in subplots
   - Normalized cross-correlation (you called it ACF) of selected IMF pairs in subplots

Install:
    pip install EMD-signal
"""

import numpy as np
import scipy.io
import matplotlib.pyplot as plt

from PyEMD import EEMD


# -----------------------------
# User variables (edit these)
# -----------------------------
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

CASE_INDEX = 0        # Python index. CASE_INDEX=0 means "case 1" in MATLAB-like numbering.
RF_FIELD   = "rf1"    # "field1" -> typically "rf1" in your codebase

COL_IDX = 50          # pick any A-line (column index). Change this to test different columns.

FS = 40e6             # sampling frequency (Hz)
TARGET_SNR_DB = 18.0  # your chosen SNR for the NOISE ADDED inside EEMD (expected SNR)
TRIALS = 20           # number of ensembles (EEMD trials)

N_IMFS = 10           # store/plot exactly 10 IMFs (pad missing with zeros)

SEED = 123            # reproducibility

# Pairs for "ACF" (actually normalized cross-correlation sequence between two IMFs)
IMF_CORR_PAIR = [[1, 2], [3, 4], [5, 6]]  # 1-based IMF numbering, as you wrote
MAX_LAG = 800         # how many lags to show on correlation plots


# -----------------------------
# Helpers
# -----------------------------
def load_oasbud_rf(data_path: str, case_index: int, rf_field: str) -> np.ndarray:
    """
    Loads rf = data[case_index].<rf_field> from the OASBUD .mat, returning float64 array (N_rows, N_cols).
    Assumption: columns are A-lines => rf[:, col]
    """
    S = scipy.io.loadmat(data_path, squeeze_me=True, struct_as_record=False)

    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check the OASBUD .mat structure.")

    data = S["data"]
    if case_index < 0 or case_index >= len(data):
        raise IndexError(f"case_index={case_index} out of range. Available cases: 0..{len(data)-1}")

    case_obj = data[case_index]
    if not hasattr(case_obj, rf_field):
        raise AttributeError(f"Case {case_index} has no field '{rf_field}'. Check available fields in the MAT.")

    rf = np.array(getattr(case_obj, rf_field), dtype=np.float64)
    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D (rows, cols). Got shape {rf.shape}")

    return rf


def noise_width_from_snr_db(signal: np.ndarray, snr_db: float) -> float:
    """
    PyEMD's EEMD uses:
        noise_std = noise_width * (max(signal) - min(signal))  [peak-to-peak]
    We want expected SNR (power) ≈ snr_db, using:
        SNR_dB = 10*log10(Ps/Pn), with Ps = mean(signal^2), Pn = noise_std^2
    So:
        noise_std = sqrt(Ps / 10^(snr_db/10))
        noise_width = noise_std / ptp(signal)
    NOTE: This gives an *expected* SNR based on the noise std PyEMD will inject.
    """
    eps = 1e-12
    s = signal.astype(np.float64, copy=False)

    Ps = float(np.mean(s * s))
    if Ps < eps:
        return 0.0

    Pn = Ps / (10.0 ** (snr_db / 10.0))
    noise_std = float(np.sqrt(Pn))

    ptp = float(np.ptp(s))
    if ptp < eps:
        return 0.0

    return noise_std / (ptp + eps)


def pad_or_truncate_imfs(imfs: np.ndarray, n_imfs: int, N: int) -> np.ndarray:
    """
    Ensures shape (n_imfs, N). Pads missing IMFs with zeros.
    """
    out = np.zeros((n_imfs, N), dtype=np.float64)

    if imfs.ndim == 1:
        imfs = imfs.reshape(1, -1)

    k = min(imfs.shape[0], n_imfs)
    out[:k, :] = imfs[:k, :]

    # If EEMD returns shorter/longer length unexpectedly, force length N
    if out.shape[1] != N:
        out = out[:, :N]

    return out


def rfft_db(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (freq_Hz, magnitude_dB) for a 1D signal using rFFT.
    Magnitude is normalized per-IMF (0 dB = that IMF's max magnitude).
    """
    eps = 1e-12
    N = x.size
    X = np.fft.rfft(x)
    mag = np.abs(X)
    mag = np.maximum(mag, eps)
    mag_db = 20.0 * np.log10(mag / np.max(mag))
    freq = np.fft.rfftfreq(N, d=1.0 / fs)
    return freq, mag_db


def norm_xcorr(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalized cross-correlation sequence (full lags).
    Returns (lags, corr_norm) where corr_norm is in [-1, 1] approximately.
    """
    eps = 1e-12
    x0 = x - np.mean(x)
    y0 = y - np.mean(y)

    corr = np.correlate(x0, y0, mode="full")
    denom = np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)) + eps
    corr_norm = corr / denom

    N = x.size
    lags = np.arange(-(N - 1), N)
    return lags, corr_norm


# -----------------------------
# Main
# -----------------------------
def main():
    # Load RF frame
    rf = load_oasbud_rf(DATA_PATH, CASE_INDEX, RF_FIELD)
    N_rows, N_cols = rf.shape
    print(f"Loaded RF: shape={rf.shape} (N_rows samples, N_cols A-lines)")
    print("Reminder: columns are A-lines => rf[:, col]")

    if not (0 <= COL_IDX < N_cols):
        raise IndexError(f"COL_IDX={COL_IDX} out of range. Valid: 0..{N_cols-1}")

    # Pick one A-line (column)
    signal = rf[:, COL_IDX].astype(np.float64, copy=False)
    N = signal.size
    t_us = (np.arange(N) / FS) * 1e6

    # Compute PyEMD noise_width from desired SNR
    noise_width = noise_width_from_snr_db(signal, TARGET_SNR_DB)
    # Expected SNR check (based on our mapping)
    Ps = float(np.mean(signal * signal))
    ptp = float(np.ptp(signal))
    noise_std = noise_width * ptp
    expected_snr_db = 10.0 * np.log10(Ps / (noise_std * noise_std + 1e-12))

    print(f"\nSelected: case_index={CASE_INDEX}, rf_field={RF_FIELD}, COL_IDX={COL_IDX}")
    print(f"TRIALS={TRIALS}, TARGET_SNR_DB={TARGET_SNR_DB}")
    print(f"Computed noise_width={noise_width:.6g}")
    print(f"(Based on PyEMD's noise_std=noise_width*ptp) expected SNR ≈ {expected_snr_db:.2f} dB")

    # EEMD
    np.random.seed(SEED)
    eemd = EEMD()
    eemd.trials = int(TRIALS)
    eemd.noise_width = float(noise_width)

    # If your PyEMD version supports noise_seed, use it
    if hasattr(eemd, "noise_seed"):
        try:
            eemd.noise_seed(SEED)
        except Exception:
            pass

    imfs_raw = eemd.eemd(signal)  # (k, N)
    imfs = pad_or_truncate_imfs(imfs_raw, N_IMFS, N)

    # Report how many IMFs were actually produced before padding
    k_raw = imfs_raw.shape[0] if (hasattr(imfs_raw, "ndim") and imfs_raw.ndim > 1) else 1
    print(f"\nEEMD produced k={k_raw} IMF(s) for this A-line. Stored exactly {N_IMFS} (padded with zeros if needed).")

    # -----------------------------
    # 1) Plot IMFs (time domain)
    # -----------------------------
    # Split into 2 figures to keep plots readable
    n1 = 5
    fig1, axes1 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig1.suptitle(f"IMFs (Time Domain) - A-line COL_IDX={COL_IDX} - IMF1..IMF{n1}")

    for i in range(n1):
        axes1[i].plot(t_us, imfs[i], linewidth=0.9)
        axes1[i].set_ylabel(f"IMF{i+1}")
        axes1[i].grid(True, alpha=0.3)
    axes1[-1].set_xlabel("Time (µs)")
    fig1.tight_layout()

    fig2, axes2 = plt.subplots(N_IMFS - n1, 1, figsize=(12, 8), sharex=True)
    fig2.suptitle(f"IMFs (Time Domain) - A-line COL_IDX={COL_IDX} - IMF{n1+1}..IMF{N_IMFS}")

    for j, i in enumerate(range(n1, N_IMFS)):
        axes2[j].plot(t_us, imfs[i], linewidth=0.9)
        axes2[j].set_ylabel(f"IMF{i+1}")
        axes2[j].grid(True, alpha=0.3)
    axes2[-1].set_xlabel("Time (µs)")
    fig2.tight_layout()

    # -----------------------------
    # 2) Plot FFTs of IMFs (rFFT)
    # -----------------------------
    # Again split into 2 figures
    fig3, axes3 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig3.suptitle(f"IMF FFT Magnitude (dB, per-IMF normalized) - IMF1..IMF{n1}")

    for i in range(n1):
        f, mag_db = rfft_db(imfs[i], FS)
        axes3[i].plot(f / 1e6, mag_db, linewidth=0.9)
        axes3[i].set_ylabel(f"IMF{i+1}")
        axes3[i].grid(True, alpha=0.3)
        axes3[i].set_ylim(-80, 5)
    axes3[-1].set_xlabel("Frequency (MHz)")
    fig3.tight_layout()

    fig4, axes4 = plt.subplots(N_IMFS - n1, 1, figsize=(12, 8), sharex=True)
    fig4.suptitle(f"IMF FFT Magnitude (dB, per-IMF normalized) - IMF{n1+1}..IMF{N_IMFS}")

    for j, i in enumerate(range(n1, N_IMFS)):
        f, mag_db = rfft_db(imfs[i], FS)
        axes4[j].plot(f / 1e6, mag_db, linewidth=0.9)
        axes4[j].set_ylabel(f"IMF{i+1}")
        axes4[j].grid(True, alpha=0.3)
        axes4[j].set_ylim(-80, 5)
    axes4[-1].set_xlabel("Frequency (MHz)")
    fig4.tight_layout()

    # -----------------------------
    # 3) "ACF" of IMF pairs (normalized cross-correlation sequences)
    # -----------------------------
    n_pairs = len(IMF_CORR_PAIR)
    fig5, axes5 = plt.subplots(n_pairs, 1, figsize=(12, 3.5 * n_pairs), sharex=True)
    fig5.suptitle("Normalized Cross-Correlation (IMF pairs) — Mode-mixing indicator")

    if n_pairs == 1:
        axes5 = [axes5]

    for ax, (a, b) in zip(axes5, IMF_CORR_PAIR):
        # 1-based to 0-based
        i = int(a) - 1
        j = int(b) - 1
        if not (0 <= i < N_IMFS and 0 <= j < N_IMFS):
            raise ValueError(f"Invalid IMF indices in pair [{a},{b}]. Must be within 1..{N_IMFS}")

        lags, c = norm_xcorr(imfs[i], imfs[j])

        # limit lags for readability
        if MAX_LAG is not None:
            mask = (lags >= -MAX_LAG) & (lags <= MAX_LAG)
            lags_plot = lags[mask]
            c_plot = c[mask]
        else:
            lags_plot = lags
            c_plot = c

        # Convert lags to time (microseconds) if you want; here we show lag in samples
        ax.plot(lags_plot, c_plot, linewidth=0.9)
        ax.axvline(0, linewidth=0.8)
        ax.set_ylabel(f"IMF{a} vs IMF{b}")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1.05, 1.05)

        # Print zero-lag correlation (quick scalar indicator)
        zero_lag_corr = c[np.where(lags == 0)[0][0]]
        ax.set_title(f"Pair IMF{a}–IMF{b} | zero-lag corr = {zero_lag_corr:.3f}")

    axes5[-1].set_xlabel("Lag (samples)")
    fig5.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
