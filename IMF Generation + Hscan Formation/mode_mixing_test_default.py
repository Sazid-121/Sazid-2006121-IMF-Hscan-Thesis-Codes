"""
Mode-decomposition test script (OASBUD .mat) — DEFAULT PyEMD EEMD SETTINGS
+ Prints the *implied* SNR (dB) of the injected EEMD noise using PyEMD's noise_width.

SNR here is computed as:
    Ps = mean(signal^2)          (power of the selected A-line)
    sigma_n = noise_width * ptp(signal)   (PyEMD definition)
    Pn = sigma_n^2
    SNR_dB = 10*log10(Ps / Pn)

NOTE: This is the expected SNR of the noise injected per trial (not the SNR of your measurement system).
"""

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from PyEMD import EEMD


# -----------------------------
# User variables (edit these)
# -----------------------------
DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

CASE_INDEX = 0        # 0 means "case 1"
RF_FIELD   = "rf1"    # e.g., "rf1"

COL_IDX = 50          # pick any A-line (column index)

FS = 40e6             # sampling frequency (Hz)
N_IMFS = 10           # store/plot exactly 10 IMFs (pad missing with zeros)

IMF_CORR_PAIR = [[1, 2], [3, 4], [5, 6]]  # 1-based IMF numbering
MAX_LAG = 800         # lags shown in correlation plots


# -----------------------------
# Helpers
# -----------------------------
def load_oasbud_rf(data_path: str, case_index: int, rf_field: str) -> np.ndarray:
    S = scipy.io.loadmat(data_path, squeeze_me=True, struct_as_record=False)
    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check the OASBUD .mat structure.")

    data = S["data"]
    if case_index < 0 or case_index >= len(data):
        raise IndexError(f"case_index={case_index} out of range. Available cases: 0..{len(data)-1}")

    case_obj = data[case_index]
    if not hasattr(case_obj, rf_field):
        raise AttributeError(f"Case {case_index} has no field '{rf_field}'.")

    rf = np.array(getattr(case_obj, rf_field), dtype=np.float64)
    if rf.ndim != 2:
        raise ValueError(f"Expected RF to be 2D (rows, cols). Got shape {rf.shape}")
    return rf


def pad_or_truncate_imfs(imfs: np.ndarray, n_imfs: int, N: int) -> np.ndarray:
    out = np.zeros((n_imfs, N), dtype=np.float64)
    if imfs.ndim == 1:
        imfs = imfs.reshape(1, -1)

    k = min(imfs.shape[0], n_imfs)
    out[:k, :] = imfs[:k, :]

    # Force length N just in case
    if out.shape[1] != N:
        out = out[:, :N]
    return out


def rfft_db(x: np.ndarray, fs: float):
    eps = 1e-12
    N = x.size
    X = np.fft.rfft(x)
    mag = np.abs(X)
    mag = np.maximum(mag, eps)
    mag_db = 20.0 * np.log10(mag / np.max(mag))
    freq = np.fft.rfftfreq(N, d=1.0 / fs)
    return freq, mag_db


def norm_xcorr(x: np.ndarray, y: np.ndarray):
    eps = 1e-12
    x0 = x - np.mean(x)
    y0 = y - np.mean(y)

    corr = np.correlate(x0, y0, mode="full")
    denom = np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)) + eps
    corr_norm = corr / denom

    N = x.size
    lags = np.arange(-(N - 1), N)
    return lags, corr_norm


def implied_snr_db_from_noise_width(signal: np.ndarray, noise_width: float) -> tuple[float, float, float]:
    """
    Computes implied SNR of the injected EEMD noise given PyEMD's definition:
        sigma_n = noise_width * ptp(signal)
    Uses Ps = mean(signal^2), Pn = sigma_n^2.
    Returns: (snr_db, Ps, sigma_n)
    """
    eps = 1e-12
    s = signal.astype(np.float64, copy=False)

    Ps = float(np.mean(s * s))  # you can swap to var(s) if you want "AC power"
    ptp = float(np.ptp(s))
    sigma_n = float(noise_width) * ptp

    Pn = sigma_n * sigma_n + eps
    snr_db = 10.0 * np.log10((Ps + eps) / Pn)
    return snr_db, Ps, sigma_n


# -----------------------------
# Main
# -----------------------------
def main():
    rf = load_oasbud_rf(DATA_PATH, CASE_INDEX, RF_FIELD)
    N_rows, N_cols = rf.shape
    print(f"Loaded RF: shape={rf.shape} (rows=samples, cols=A-lines)")
    print("Reminder: columns are A-lines => rf[:, col]")

    if not (0 <= COL_IDX < N_cols):
        raise IndexError(f"COL_IDX={COL_IDX} out of range. Valid: 0..{N_cols-1}")

    signal = rf[:, COL_IDX].astype(np.float64, copy=False)
    N = signal.size
    t_us = (np.arange(N) / FS) * 1e6

    # -------------------------
    # EEMD DEFAULTS
    # -------------------------
    eemd = EEMD()  # <-- uses default trials, default noise_width, default randomness
    print("\nUsing PyEMD EEMD DEFAULT parameters (not manually set).")

    if hasattr(eemd, "trials"):
        print(f"eemd.trials (default)      = {eemd.trials}")
    if hasattr(eemd, "noise_width"):
        print(f"eemd.noise_width (default) = {eemd.noise_width}")

        # Print implied SNR from default noise_width
        snr_db, Ps, sigma_n = implied_snr_db_from_noise_width(signal, eemd.noise_width)
        print("\nImplied injected-noise SNR (based on PyEMD noise_width):")
        print(f"  Ps = mean(signal^2)            = {Ps:.6g}")
        print(f"  ptp(signal)                    = {np.ptp(signal):.6g}")
        print(f"  sigma_noise = noise_width*ptp  = {sigma_n:.6g}")
        print(f"  implied SNR_dB                 = {snr_db:.2f} dB")

    # Run EEMD
    imfs_raw = eemd.eemd(signal)
    imfs = pad_or_truncate_imfs(imfs_raw, N_IMFS, N)

    k_raw = imfs_raw.shape[0] if (hasattr(imfs_raw, "ndim") and imfs_raw.ndim > 1) else 1
    print(f"\nEEMD produced k={k_raw} IMF(s) for this A-line. Stored exactly {N_IMFS} (padded with zeros if needed).")

    # -------------------------
    # 1) IMFs (time domain)
    # -------------------------
    n1 = 5
    fig1, axes1 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig1.suptitle(f"IMFs (Time Domain) - DEFAULT EEMD - COL_IDX={COL_IDX} - IMF1..IMF{n1}")
    for i in range(n1):
        axes1[i].plot(t_us, imfs[i], linewidth=0.9)
        axes1[i].set_ylabel(f"IMF{i+1}")
        axes1[i].grid(True, alpha=0.3)
    axes1[-1].set_xlabel("Time (µs)")
    fig1.tight_layout()

    fig2, axes2 = plt.subplots(N_IMFS - n1, 1, figsize=(12, 8), sharex=True)
    fig2.suptitle(f"IMFs (Time Domain) - DEFAULT EEMD - COL_IDX={COL_IDX} - IMF{n1+1}..IMF{N_IMFS}")
    for j, i in enumerate(range(n1, N_IMFS)):
        axes2[j].plot(t_us, imfs[i], linewidth=0.9)
        axes2[j].set_ylabel(f"IMF{i+1}")
        axes2[j].grid(True, alpha=0.3)
    axes2[-1].set_xlabel("Time (µs)")
    fig2.tight_layout()

    # -------------------------
    # 2) FFTs of IMFs
    # -------------------------
    fig3, axes3 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig3.suptitle(f"IMF FFT Magnitude (dB, per-IMF normalized) - DEFAULT EEMD - IMF1..IMF{n1}")
    for i in range(n1):
        f, mag_db = rfft_db(imfs[i], FS)
        axes3[i].plot(f / 1e6, mag_db, linewidth=0.9)
        axes3[i].set_ylabel(f"IMF{i+1}")
        axes3[i].grid(True, alpha=0.3)
        axes3[i].set_ylim(-80, 5)
    axes3[-1].set_xlabel("Frequency (MHz)")
    fig3.tight_layout()

    fig4, axes4 = plt.subplots(N_IMFS - n1, 1, figsize=(12, 8), sharex=True)
    fig4.suptitle(f"IMF FFT Magnitude (dB, per-IMF normalized) - DEFAULT EEMD - IMF{n1+1}..IMF{N_IMFS}")
    for j, i in enumerate(range(n1, N_IMFS)):
        f, mag_db = rfft_db(imfs[i], FS)
        axes4[j].plot(f / 1e6, mag_db, linewidth=0.9)
        axes4[j].set_ylabel(f"IMF{i+1}")
        axes4[j].grid(True, alpha=0.3)
        axes4[j].set_ylim(-80, 5)
    axes4[-1].set_xlabel("Frequency (MHz)")
    fig4.tight_layout()

    # -------------------------
    # 3) Normalized cross-correlation of IMF pairs
    # -------------------------
    n_pairs = len(IMF_CORR_PAIR)
    fig5, axes5 = plt.subplots(n_pairs, 1, figsize=(12, 3.5 * n_pairs), sharex=True)
    fig5.suptitle("Normalized Cross-Correlation (IMF pairs) — DEFAULT EEMD")

    if n_pairs == 1:
        axes5 = [axes5]

    for ax, (a, b) in zip(axes5, IMF_CORR_PAIR):
        i = int(a) - 1
        j = int(b) - 1
        if not (0 <= i < N_IMFS and 0 <= j < N_IMFS):
            raise ValueError(f"Invalid IMF indices in pair [{a},{b}]. Must be within 1..{N_IMFS}")

        lags, c = norm_xcorr(imfs[i], imfs[j])

        if MAX_LAG is not None:
            mask = (lags >= -MAX_LAG) & (lags <= MAX_LAG)
            lags_plot = lags[mask]
            c_plot = c[mask]
        else:
            lags_plot = lags
            c_plot = c

        ax.plot(lags_plot, c_plot, linewidth=0.9)
        ax.axvline(0, linewidth=0.8)
        ax.set_ylabel(f"IMF{a} vs IMF{b}")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1.05, 1.05)

        zero_lag_corr = c[np.where(lags == 0)[0][0]]
        ax.set_title(f"Pair IMF{a}–IMF{b} | zero-lag corr = {zero_lag_corr:.3f}")

    axes5[-1].set_xlabel("Lag (samples)")
    fig5.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
