"""
IMF inspection script (loads saved per-column .npy IMFs)

What it does:
1) Loads saved IMFs for a chosen column (e.g., col 50) from a folder.
2) Plots:
   - IMFs (time-domain) in subplots
   - FFT magnitude of each IMF in subplots
   - Normalized cross-correlation (CCF) of selected IMF pairs in subplots
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# User variables (edit these)
# -----------------------------
IMF_FOLDER = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\RF1_case0_all_IMFs\per_column_imfs"

CASE_INDEX = 0         # case 1
RF_FIELD = "rf1"
COL_IDX = 49           # 1-based column index as you say "col 50" (matches filename col0050)

FILE_PREFIX = f"oasbud_case{CASE_INDEX+1}_{RF_FIELD}"
IMF_FILE = os.path.join(IMF_FOLDER, f"{FILE_PREFIX}_col{COL_IDX:04d}.npy")

FS = 40e6              # sampling frequency (Hz)
N_IMFS = 10            # expecting 10 IMFs saved

IMF_CORR_PAIR = [[1, 2], [3, 4], [5, 6]]  # 1-based IMF numbering
MAX_LAG = 800          # lags shown in correlation plots

# -----------------------------
# Helpers
# -----------------------------
def rfft_db(x: np.ndarray, fs: float):
    """(freq_Hz, magnitude_dB) where 0 dB = max magnitude of that IMF."""
    eps = 1e-12
    N = x.size
    X = np.fft.rfft(x)
    mag = np.abs(X)
    mag = np.maximum(mag, eps)
    mag_db = 20.0 * np.log10(mag / np.max(mag))
    freq = np.fft.rfftfreq(N, d=1.0 / fs)
    return freq, mag_db


def norm_xcorr(x: np.ndarray, y: np.ndarray):
    """
    Normalized cross-correlation (full lags).
    This is NOT autocorrelation unless x==y.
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
    if not os.path.exists(IMF_FILE):
        raise FileNotFoundError(f"IMF file not found:\n{IMF_FILE}")

    imfs = np.load(IMF_FILE)  # expected (10, N_rows)
    if imfs.ndim != 2:
        raise ValueError(f"Expected saved IMFs to be 2D (N_IMFS, N_rows). Got shape {imfs.shape}")

    if imfs.shape[0] != N_IMFS:
        print(f"Warning: file has {imfs.shape[0]} IMFs, expected {N_IMFS}. Will plot what exists.")
        N_plot = imfs.shape[0]
    else:
        N_plot = N_IMFS

    N_rows = imfs.shape[1]
    t_us = (np.arange(N_rows) / FS) * 1e6

    print(f"Loaded: {IMF_FILE}")
    print(f"IMFs shape: {imfs.shape} (IMFs, samples)")
    print(f"Column: {COL_IDX} | Fs={FS/1e6:.1f} MHz")

    # -----------------------------
    # 1) Plot IMFs (time domain)
    # -----------------------------
    n1 = min(5, N_plot)

    fig1, axes1 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig1.suptitle(f"Saved IMFs (Time Domain) - COL={COL_IDX} - IMF1..IMF{n1}")

    if n1 == 1:
        axes1 = [axes1]

    for i in range(n1):
        axes1[i].plot(t_us, imfs[i], linewidth=0.9)
        axes1[i].set_ylabel(f"IMF{i+1}")
        axes1[i].grid(True, alpha=0.3)
    axes1[-1].set_xlabel("Time (µs)")
    fig1.tight_layout()

    if N_plot > n1:
        fig2, axes2 = plt.subplots(N_plot - n1, 1, figsize=(12, 8), sharex=True)
        fig2.suptitle(f"Saved IMFs (Time Domain) - COL={COL_IDX} - IMF{n1+1}..IMF{N_plot}")

        if (N_plot - n1) == 1:
            axes2 = [axes2]

        for j, i in enumerate(range(n1, N_plot)):
            axes2[j].plot(t_us, imfs[i], linewidth=0.9)
            axes2[j].set_ylabel(f"IMF{i+1}")
            axes2[j].grid(True, alpha=0.3)
        axes2[-1].set_xlabel("Time (µs)")
        fig2.tight_layout()

    # -----------------------------
    # 2) Plot FFT magnitude of IMFs
    # -----------------------------
    fig3, axes3 = plt.subplots(n1, 1, figsize=(12, 8), sharex=True)
    fig3.suptitle(f"Saved IMFs FFT Magnitude (dB, per-IMF normalized) - IMF1..IMF{n1}")

    if n1 == 1:
        axes3 = [axes3]

    for i in range(n1):
        f, mag_db = rfft_db(imfs[i], FS)
        axes3[i].plot(f / 1e6, mag_db, linewidth=0.9)
        axes3[i].set_ylabel(f"IMF{i+1}")
        axes3[i].grid(True, alpha=0.3)
        axes3[i].set_ylim(-80, 5)
    axes3[-1].set_xlabel("Frequency (MHz)")
    fig3.tight_layout()

    if N_plot > n1:
        fig4, axes4 = plt.subplots(N_plot - n1, 1, figsize=(12, 8), sharex=True)
        fig4.suptitle(f"Saved IMFs FFT Magnitude (dB, per-IMF normalized) - IMF{n1+1}..IMF{N_plot}")

        if (N_plot - n1) == 1:
            axes4 = [axes4]

        for j, i in enumerate(range(n1, N_plot)):
            f, mag_db = rfft_db(imfs[i], FS)
            axes4[j].plot(f / 1e6, mag_db, linewidth=0.9)
            axes4[j].set_ylabel(f"IMF{i+1}")
            axes4[j].grid(True, alpha=0.3)
            axes4[j].set_ylim(-80, 5)
        axes4[-1].set_xlabel("Frequency (MHz)")
        fig4.tight_layout()

    # -----------------------------
    # 3) Plot normalized cross-correlation (CCF) of IMF pairs
    # -----------------------------
    n_pairs = len(IMF_CORR_PAIR)
    fig5, axes5 = plt.subplots(n_pairs, 1, figsize=(12, 3.5 * n_pairs), sharex=True)
    fig5.suptitle("Normalized Cross-Correlation (IMF pairs) — from saved IMFs")

    if n_pairs == 1:
        axes5 = [axes5]

    for ax, (a, b) in zip(axes5, IMF_CORR_PAIR):
        i = int(a) - 1
        j = int(b) - 1
        if not (0 <= i < N_plot and 0 <= j < N_plot):
            raise ValueError(f"Invalid IMF indices in pair [{a},{b}]. Must be within 1..{N_plot}")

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
