"""
Audio data augmentation pipeline for training accuracy improvement.

Applies random augmentations to raw audio or spectrograms during training.
Used in run_training.py to expand the effective training dataset.
"""

import numpy as np
import librosa


def time_stretch(y: np.ndarray, rate_range: tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
    """Stretch/compress audio in time by a random factor."""
    rate = np.random.uniform(*rate_range)
    return librosa.effects.time_stretch(y, rate=rate)


def pitch_shift(
    y: np.ndarray, sr: int = 16000, n_steps_range: tuple[float, float] = (-2.0, 2.0)
) -> np.ndarray:
    """Shift pitch by a random number of semitones."""
    n_steps = np.random.uniform(*n_steps_range)
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def add_noise(y: np.ndarray, noise_level_range: tuple[float, float] = (0.002, 0.015)) -> np.ndarray:
    """Add random white noise."""
    noise_level = np.random.uniform(*noise_level_range)
    noise = np.random.randn(len(y)).astype(np.float32) * noise_level
    return y + noise


def volume_variation(y: np.ndarray, gain_range: tuple[float, float] = (0.7, 1.3)) -> np.ndarray:
    """Apply random gain (volume) scaling."""
    gain = np.random.uniform(*gain_range)
    return y * gain


def spec_augment(
    spec: np.ndarray,
    freq_mask_max: int = 15,
    time_mask_max: int = 20,
    num_masks: int = 2,
) -> np.ndarray:
    """
    SpecAugment: random frequency and time masking on a spectrogram.
    Input shape: (H, W) or (H, W, C).
    """
    aug = spec.copy()
    h, w = aug.shape[0], aug.shape[1]

    for _ in range(num_masks):
        # Frequency mask
        f = np.random.randint(0, min(freq_mask_max, h))
        f0 = np.random.randint(0, h - f)
        aug[f0 : f0 + f, :] = 0

        # Time mask
        t = np.random.randint(0, min(time_mask_max, w))
        t0 = np.random.randint(0, w - t)
        aug[:, t0 : t0 + t] = 0

    return aug


def augment_audio(y: np.ndarray, sr: int = 16000, p: float = 0.5) -> np.ndarray:
    """
    Apply a random subset of audio-level augmentations.
    Each augmentation is applied independently with probability p.
    """
    augmented = y.copy()

    if np.random.random() < p:
        try:
            augmented = time_stretch(augmented)
        except Exception:
            pass  # time_stretch can fail on very short clips

    if np.random.random() < p:
        augmented = pitch_shift(augmented, sr=sr)

    if np.random.random() < p:
        augmented = add_noise(augmented)

    if np.random.random() < p:
        augmented = volume_variation(augmented)

    return augmented


def augment_spectrogram(spec: np.ndarray, p: float = 0.5) -> np.ndarray:
    """
    Apply SpecAugment masking to a spectrogram image.
    Input shape: (H, W, 3) float32.
    """
    if np.random.random() < p:
        return spec_augment(spec)
    return spec
