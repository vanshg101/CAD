"""
Mel-spectrogram conversion utility.

Converts a WAV file into a (224, 224, 3) float32 numpy array suitable
for MobileNetV2 input. The pipeline is:

    WAV → resample to target_sr → normalize → mel-spectrogram (dB) →
    resize to (224, 224) → stack to 3-channel (RGB) → scale to [0, 1]
"""

from pathlib import Path

import librosa
import numpy as np
from PIL import Image


# ----- defaults (tunable) -----
DEFAULT_SR = 16000
DEFAULT_N_MELS = 128
DEFAULT_HOP_LENGTH = 512
DEFAULT_FMAX = 8000
DEFAULT_TARGET_DURATION = 3.0  # seconds – pad/trim all clips to this
MODEL_INPUT_SIZE = (224, 224)


def load_and_normalize(
    wav_path: str | Path,
    target_sr: int = DEFAULT_SR,
    target_duration: float = DEFAULT_TARGET_DURATION,
) -> np.ndarray:
    """Load WAV, resample, pad/trim to fixed length, peak-normalize."""
    y, sr = librosa.load(str(wav_path), sr=target_sr, mono=True)

    target_len = int(target_sr * target_duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    return y


def audio_to_melspec(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    n_mels: int = DEFAULT_N_MELS,
    hop_length: int = DEFAULT_HOP_LENGTH,
    fmax: int = DEFAULT_FMAX,
) -> np.ndarray:
    """Convert raw audio array to log-mel spectrogram (dB scale)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, fmax=fmax
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def melspec_to_image(mel_db: np.ndarray, size: tuple[int, int] = MODEL_INPUT_SIZE) -> np.ndarray:
    """
    Resize mel-spectrogram to (H, W) and stack into 3-channel image.

    Returns float32 array with shape (H, W, 3), values in [0, 1].
    """
    # Normalize to [0, 255] for clean resizing
    mn, mx = mel_db.min(), mel_db.max()
    if mx - mn > 0:
        img_0_1 = (mel_db - mn) / (mx - mn)
    else:
        img_0_1 = np.zeros_like(mel_db)

    img_uint8 = (img_0_1 * 255).astype(np.uint8)

    pil_img = Image.fromarray(img_uint8, mode="L")
    pil_img = pil_img.resize(size, Image.BICUBIC)

    arr = np.asarray(pil_img, dtype=np.float32) / 255.0  # (H, W), [0,1]
    arr_3ch = np.stack([arr, arr, arr], axis=-1)  # (H, W, 3)
    return arr_3ch


def wav_to_model_input(
    wav_path: str | Path,
    target_sr: int = DEFAULT_SR,
    target_duration: float = DEFAULT_TARGET_DURATION,
    n_mels: int = DEFAULT_N_MELS,
    hop_length: int = DEFAULT_HOP_LENGTH,
    fmax: int = DEFAULT_FMAX,
) -> np.ndarray:
    """
    End-to-end: WAV file → (224, 224, 3) float32 array for model.

    This is the primary public API of this module.
    """
    y = load_and_normalize(wav_path, target_sr=target_sr, target_duration=target_duration)
    mel_db = audio_to_melspec(y, sr=target_sr, n_mels=n_mels, hop_length=hop_length, fmax=fmax)
    img = melspec_to_image(mel_db)
    return img


def wav_to_melspec_save(
    wav_path: str | Path,
    out_path: str | Path,
    **kwargs,
) -> np.ndarray:
    """Convert WAV to model input and save as .npy file. Returns the array."""
    arr = wav_to_model_input(wav_path, **kwargs)
    np.save(str(out_path), arr)
    return arr
