import numpy as np
import matplotlib.pyplot as plt
from scipy.special import eval_hermite

# -----------------------------
# Basic parameters
# -----------------------------
Fs = 40e6          # OASBUD sampling frequency
Nker = 256         # filter length

# Shift parameters
# Increase value -> center frequency moves right
# Decrease value -> center frequency moves left
gh2_shift = 1.4
gh8_shift = 1.4

# Time axis for kernels
t = np.linspace(-0.68125e-6, 0.68125e-6, Nker)

# -----------------------------
# GH2 kernel
# -----------------------------
x2 = gh2_shift * t * Fs
gh2 = eval_hermite(2, x2) * np.exp(-(x2**2))
gh2 = gh2 * np.hamming(Nker)
gh2 = gh2 / np.sqrt(np.sum(gh2**2))

# -----------------------------
# GH8 kernel
# -----------------------------
x8 = gh8_shift * t * Fs
gh8 = eval_hermite(8, x8) * np.exp(-(x8**2))
gh8 = gh8 * np.hamming(Nker)
gh8 = gh8 / np.sqrt(np.sum(gh8**2))

# -----------------------------
# Frequency spectra
# -----------------------------
freq = np.fft.rfftfreq(Nker, d=1/Fs)

GH2_spec = np.abs(np.fft.rfft(gh2))
GH8_spec = np.abs(np.fft.rfft(gh8))

# Normalize spectra for plotting
GH2_spec = GH2_spec / np.max(GH2_spec)
GH8_spec = GH8_spec / np.max(GH8_spec)

# Peak frequencies
gh2_peak = freq[np.argmax(GH2_spec)]
gh8_peak = freq[np.argmax(GH8_spec)]

print("GH2 peak frequency =", gh2_peak/1e6, "MHz")
print("GH8 peak frequency =", gh8_peak/1e6, "MHz")

diff = GH2_spec - GH8_spec
cross_idx = np.where(np.diff(np.sign(diff)) != 0)[0][0]

f0 = freq[cross_idx]
f1 = freq[cross_idx + 1]
d0 = diff[cross_idx]
d1 = diff[cross_idx + 1]

cross_freq = f0 - d0 * (f1 - f0) / (d1 - d0)

print("Crossing frequency =", cross_freq / 1e6, "MHz")

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(7, 4.8))

plt.plot(freq, GH2_spec, 'r', linewidth=2, label='GH2')
plt.plot(freq, GH8_spec, 'b', linewidth=2, label='GH8')

plt.xlim([0, 20e6])
plt.ylim([0, 1.1])

plt.xlabel('Frequency / Hz')
plt.ylabel('Normalized amplitude')
plt.title('Frequency spectra of GH2 and GH8 filters')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()