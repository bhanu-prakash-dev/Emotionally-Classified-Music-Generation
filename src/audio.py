"""Log-mel settings shared by every step (matches bigvgan_v2_22khz_80band_256x)."""
import librosa
import numpy as np

SR = 22050
N_FFT = 1024
WIN = 1024
HOP = 256
N_MELS = 80
FMIN = 0
FMAX = SR / 2

# 432 frames is about 5.02 s and divides by 16, which keeps CNN/VAE shapes clean.
FRAMES = 432
SAMPLES = FRAMES * HOP

MEL_BASIS = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)


def log_mel(y):
    """Waveform -> (80, len(y) // HOP) log-mel, computed the way BigVGAN does it."""
    pad = (N_FFT - HOP) // 2
    y = np.pad(np.clip(y, -1.0, 1.0), pad, mode="reflect")
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                        window="hann", center=False)
    magnitude = np.sqrt(np.abs(stft) ** 2 + 1e-9)
    return np.log(np.clip(MEL_BASIS @ magnitude, 1e-5, None))
