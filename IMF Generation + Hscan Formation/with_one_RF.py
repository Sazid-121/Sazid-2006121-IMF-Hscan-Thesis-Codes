import os
import numpy as np
import scipy.io
from scipy.signal import convolve, hilbert
from scipy.special import eval_hermite
from PIL import Image

# pip install EMD-signal
from PyEMD import EEMD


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


def rf_to_hscan_imf1_only(
    dataPath: str,
    case_index: int = 0,
    rf_field: str = "rf1",
    out_dir: str = r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\IMF1_only",
    out_size: int = 299,
    Fs: float = 40e6,
    DR: float = 60.0,
    Nker: int = 256,
    eemd_trials: int = 20,          # <-- requested
    eemd_noise_width: float = 0.2,
    seed: int = 123,
):
    """
    Creates ONLY the H-scan image for IMF1.
    Assumes A-lines are columns: rf[:, col]
    Dominant channel per pixel:
      - Red = GH2 envelope if GH2 >= GH8
      - Blue = GH8 envelope otherwise
      - Green = 0
    Output image resized to out_size x out_size.
    """

    # -------------------------
    # Load RF
    # -------------------------
    S = scipy.io.loadmat(dataPath, squeeze_me=True, struct_as_record=False)
    data = S["data"]
    rf = np.array(getattr(data[case_index], rf_field), dtype=np.float64)  # (rows, cols)
    N_rows, N_cols = rf.shape
    print(f"Loaded RF: case={case_index}, field={rf_field}, shape={rf.shape}")

    # -------------------------
    # GH kernels
    # -------------------------
    gh2 = make_gh_kernel(order=2, Fs=Fs, Nker=Nker)
    gh8 = make_gh_kernel(order=8, Fs=Fs, Nker=Nker)

    # -------------------------
    # Output directory
    # -------------------------
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------
    # EEMD setup
    # -------------------------
    rng = np.random.default_rng(seed)
    eemd = EEMD()
    eemd.trials = int(eemd_trials)
    eemd.noise_width = float(eemd_noise_width)

    # -------------------------
    # Allocate ONLY 2D images for IMF1
    # -------------------------
    env2_img = np.zeros((N_rows, N_cols), dtype=np.float32)  # GH2 envelope
    env8_img = np.zeros((N_rows, N_cols), dtype=np.float32)  # GH8 envelope
    max_env2 = 0.0
    max_env8 = 0.0

    # -------------------------
    # Process each A-line (column)
    # -------------------------
    for col in range(N_cols):
        print(col)
        signal = rf[:, col].astype(np.float64, copy=False)

        # Make EEMD reproducible-ish per column
        np.random.seed(int(rng.integers(0, 2**31 - 1)))

        imfs = eemd.eemd(signal)  # (k, N_rows) usually
        if imfs.ndim == 1:
            imfs = imfs.reshape(1, -1)

        # IMF1: if missing, use zeros
        if imfs.shape[0] >= 1:
            imf1 = imfs[0, :]
        else:
            imf1 = np.zeros(N_rows, dtype=np.float64)

        # Convolve with GH2 and GH8
        c2 = convolve(imf1, gh2, mode="same", method="auto")
        c8 = convolve(imf1, gh8, mode="same", method="auto")

        # Envelope
        e2 = np.abs(hilbert(c2)).astype(np.float32)
        e8 = np.abs(hilbert(c8)).astype(np.float32)

        env2_img[:, col] = e2
        env8_img[:, col] = e8

        m2 = float(e2.max())
        m8 = float(e8.max())
        if m2 > max_env2:
            max_env2 = m2
        if m8 > max_env8:
            max_env8 = m8

        if (col + 1) % 25 == 0 or (col + 1) == N_cols:
            print(f"Processed A-line {col+1}/{N_cols}")

    # -------------------------
    # Log compression + dominant channel
    # -------------------------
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

    # -------------------------
    # Resize + save
    # -------------------------
    base_name = f"case{case_index}_{rf_field}_IMF1"
    out_path = os.path.join(out_dir, f"{base_name}.png")

    hscan_u8 = (np.clip(hscan, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(hscan_u8, mode="RGB")
    pil_img = pil_img.resize((out_size, out_size), resample=Image.BILINEAR)
    pil_img.save(out_path)

    print(f"Saved IMF1 H-scan image to: {out_path}")


if __name__ == "__main__":
    dataPath = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

    rf_to_hscan_imf1_only(
        dataPath=dataPath,
        case_index=0,
        rf_field="rf1",
        out_dir=r"D:\Thesis 2\My Hscan Code\Hscan with one IMF\IMF1_only",
        out_size=299,
        Fs=40e6,
        DR=60.0,
        Nker=256,
        eemd_trials=2,        # <-- requested
        eemd_noise_width=0.2,
        seed=123,
    )
