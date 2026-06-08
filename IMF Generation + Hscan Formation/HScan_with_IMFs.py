import os
import numpy as np
from scipy.signal import convolve, hilbert
from scipy.special import eval_hermite
from PIL import Image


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


def hscan_from_saved_imfs_per_column(
    imf_folder: str,
    out_dir: str,
    file_prefix: str,
    n_cols: int = 510,
    n_imfs: int = 10,
    out_size: int = 512,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    save_only_these_imfs=None,   # e.g. [1,2,3] ; if None -> save all 1..n_imfs
    skip_missing_cols: bool = False,
):
    """
    Builds H-scan images for IMF1..IMF{n_imfs} using SAVED per-column IMF .npy files.
    Does NOT run EEMD again.

    Assumptions:
    - Each saved file is: {file_prefix}_colXXXX.npy (XXXX is 1-based, zero-padded)
    - Each file contains: float32 array (n_imfs, N_rows)
        where row dimension = samples in that A-line (depth),
        and columns (across files) form the RF frame.
    - A-lines are columns in the final image (col 1..n_cols).

    Output:
    - Saves one PNG per IMF: case..._IMF1.png ... case..._IMF{n_imfs}.png
      resized to out_size x out_size.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Decide which IMFs to save
    if save_only_these_imfs is None:
        imf_list = list(range(1, n_imfs + 1))
    else:
        imf_list = [int(x) for x in save_only_these_imfs]
        for k in imf_list:
            if k < 1 or k > n_imfs:
                raise ValueError(f"IMF index {k} out of range. Must be 1..{n_imfs}")

    # Load first available column to get N_rows
    first_path = os.path.join(imf_folder, f"{file_prefix}_col{1:04d}.npy")
    if not os.path.exists(first_path):
        raise FileNotFoundError(f"Cannot find first column file: {first_path}")

    first_imfs = np.load(first_path)
    if first_imfs.ndim != 2:
        raise ValueError(f"Expected (n_imfs, N_rows) in {first_path}, got {first_imfs.shape}")
    if first_imfs.shape[0] < n_imfs:
        raise ValueError(f"{first_path} has only {first_imfs.shape[0]} IMFs, expected >= {n_imfs}")

    N_rows = first_imfs.shape[1]
    del first_imfs

    print(f"Detected N_rows={N_rows} from: {first_path}")
    print(f"Using n_cols={n_cols}, n_imfs={n_imfs}")
    print(f"IMFs to generate: {imf_list}")

    # GH kernels
    gh2 = make_gh_kernel(order=2, Fs=Fs, Nker=Nker)
    gh8 = make_gh_kernel(order=8, Fs=Fs, Nker=Nker)

    # Loop over requested IMFs and build H-scan
    for imf_idx in imf_list:
        print(f"\n========== Building H-scan for IMF{imf_idx} ==========")

        env2_img = np.zeros((N_rows, n_cols), dtype=np.float32)
        env8_img = np.zeros((N_rows, n_cols), dtype=np.float32)
        max_env2 = 0.0
        max_env8 = 0.0

        for col in range(1, n_cols + 1):  # 1-based for filenames
            col_path = os.path.join(imf_folder, f"{file_prefix}_col{col:04d}.npy")

            if not os.path.exists(col_path):
                if skip_missing_cols:
                    # leave this column as zeros
                    if col % 25 == 0 or col == n_cols:
                        print(f"IMF{imf_idx}: processed {col}/{n_cols} (missing col file)", end="\r")
                    continue
                else:
                    raise FileNotFoundError(f"Missing column file: {col_path}")

            imfs_col = np.load(col_path)  # (n_imfs, N_rows)
            if imfs_col.ndim != 2:
                raise ValueError(f"Expected 2D array in {col_path}, got shape {imfs_col.shape}")
            if imfs_col.shape[0] < imf_idx or imfs_col.shape[1] != N_rows:
                raise ValueError(
                    f"Shape mismatch in {col_path}: got {imfs_col.shape}, expected (>= {n_imfs}, {N_rows})"
                )

            imf = imfs_col[imf_idx - 1, :].astype(np.float64, copy=False)

            # Convolve with GH2 and GH8
            c2 = convolve(imf, gh2, mode="same", method="auto")
            c8 = convolve(imf, gh8, mode="same", method="auto")

            # Envelope
            e2 = np.abs(hilbert(c2)).astype(np.float32)
            e8 = np.abs(hilbert(c8)).astype(np.float32)

            # Fill image column (0-based in arrays)
            env2_img[:, col - 1] = e2
            env8_img[:, col - 1] = e8

            # Track maxima
            m2 = float(e2.max())
            m8 = float(e8.max())
            if m2 > max_env2:
                max_env2 = m2
            if m8 > max_env8:
                max_env8 = m8

            # progress
            if col % 25 == 0 or col == n_cols:
                print(f"IMF{imf_idx}: processed {col}/{n_cols}", end="\r")

        print("")  # newline after progress

        # Log compression + dominant channel
        img2 = log_compress_normalize(env2_img, max_env2, DR=DR)
        img8 = log_compress_normalize(env8_img, max_env8, DR=DR)

        red_mask = img2 >= img8
        blue_mask = ~red_mask

        R = np.zeros_like(img2, dtype=np.float32)
        G = np.zeros_like(img2, dtype=np.float32)
        B = np.zeros_like(img2, dtype=np.float32)

        R[red_mask] = img2[red_mask]
        B[blue_mask] = img8[blue_mask]

        hscan = np.stack([R, G, B], axis=-1)  # float32 [0,1]

        # Resize + save
        out_path = os.path.join(out_dir, f"{file_prefix}_IMF{imf_idx}.png")

        hscan_u8 = (np.clip(hscan, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(hscan_u8, mode="RGB")
        pil_img = pil_img.resize((out_size, out_size), resample=Image.BILINEAR)
        pil_img.save(out_path)

        print(f"Saved H-scan for IMF{imf_idx}: {out_path}")


if __name__ == "__main__":
    # Folder where you saved per-column IMFs
    IMF_FOLDER = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\RF1_case0_all_IMFs\per_column_imfs"

    # Output folder for H-scan images
    OUT_DIR = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\Hscan_each_IMF_from_saved"

    CASE_INDEX = 0
    RF_FIELD = "rf1"
    FILE_PREFIX = f"oasbud_case{CASE_INDEX+1}_{RF_FIELD}"

    hscan_from_saved_imfs_per_column(
        imf_folder=IMF_FOLDER,
        out_dir=OUT_DIR,
        file_prefix=FILE_PREFIX,
        n_cols=510,        # you said 510 columns
        n_imfs=10,
        out_size=512,      # requested 512x512
        Fs=40e6,
        DR=60.0,
        Nker=256,
        save_only_these_imfs=None,  # None => save IMF1..IMF10
        skip_missing_cols=False,
    )
