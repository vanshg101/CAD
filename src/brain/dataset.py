"""
Dataset builder for the sound classifier.

Walks data/raw_triggers/{class}/, converts each WAV to a mel-spectrogram
numpy array via spectrogram.py, optionally caches to data/spectrograms/,
and returns train/val/test splits ready for model.fit().

Class list is loaded dynamically from sounds.json (sorted by ID).
Falls back to scanning subdirectories if sounds.json is missing.

Usage (as library):
    from brain.dataset import build_dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = build_dataset()

Usage (standalone quick check):
    python -m brain.dataset
"""

import json
import random
from pathlib import Path

import numpy as np

from brain.spectrogram import wav_to_model_input

DEFAULT_RAW_DIR = Path("data/raw_triggers")
DEFAULT_SPEC_DIR = Path("data/spectrograms")
SOUNDS_JSON = Path("sounds.json")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (implicit)


def load_class_names(sounds_path: Path = SOUNDS_JSON, raw_dir: Path = DEFAULT_RAW_DIR) -> list[str]:
    """Load class names from sounds.json (sorted by ID), or scan directories as fallback."""
    if sounds_path.exists():
        with open(sounds_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        classes = data.get("classes", {})
        if classes:
            # Sort by ID for consistent label ordering
            return [name for name, _ in sorted(classes.items(), key=lambda x: x[1]["id"])]
    # Fallback: scan raw_dir subdirectories
    if raw_dir.exists():
        return sorted(d.name for d in raw_dir.iterdir() if d.is_dir() and list(d.glob("*.wav")))
    return []


def _gather_samples(
    raw_dir: Path,
    spec_dir: Path,
    class_names: list[str],
    use_cache: bool = True,
) -> tuple[list[np.ndarray], list[int]]:
    """Walk class dirs, convert WAVs to spectrograms, return arrays + labels."""
    arrays: list[np.ndarray] = []
    labels: list[int] = []

    for label_idx, cls in enumerate(class_names):
        cls_raw = raw_dir / cls
        cls_spec = spec_dir / cls
        cls_spec.mkdir(parents=True, exist_ok=True)

        if not cls_raw.exists():
            print(f"  WARNING: {cls_raw} not found — skipping class '{cls}'")
            continue

        wavs = sorted(cls_raw.glob("*.wav"))
        if not wavs:
            print(f"  WARNING: no WAVs in {cls_raw} — skipping class '{cls}'")
            continue

        for wav_path in wavs:
            npy_path = cls_spec / (wav_path.stem + ".npy")

            if use_cache and npy_path.exists():
                arr = np.load(str(npy_path))
            else:
                try:
                    arr = wav_to_model_input(wav_path)
                    if use_cache:
                        np.save(str(npy_path), arr)
                except Exception as e:
                    print(f"  ERROR processing {wav_path}: {e}")
                    continue

            arrays.append(arr)
            labels.append(label_idx)

        print(f"  {cls:15s}: {len([l for l in labels if l == label_idx])} samples")

    return arrays, labels


def _split(
    arrays: list[np.ndarray],
    labels: list[int],
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Stratified-ish split into train/val/test."""
    combined = list(zip(arrays, labels))
    random.seed(seed)
    random.shuffle(combined)

    n = len(combined)
    n_train = max(1, int(n * TRAIN_RATIO))
    n_val = max(1, int(n * VAL_RATIO))

    train = combined[:n_train]
    val = combined[n_train : n_train + n_val]
    test = combined[n_train + n_val :]

    # If test is empty, take last sample from train
    if not test and len(train) > 2:
        test = [train.pop()]

    def to_arrays(pairs):
        if not pairs:
            return np.empty((0, 224, 224, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
        xs, ys = zip(*pairs)
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32)

    return to_arrays(train), to_arrays(val), to_arrays(test)


def build_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    spec_dir: Path = DEFAULT_SPEC_DIR,
    class_names: list[str] | None = None,
    use_cache: bool = True,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    list[str],
]:
    """
    Build full dataset from raw WAVs.

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
    """
    if class_names is None:
        class_names = load_class_names()

    print("Building dataset...")
    arrays, labels = _gather_samples(raw_dir, spec_dir, class_names, use_cache)

    if not arrays:
        raise RuntimeError(
            f"No samples found. Ensure WAV files exist in subdirectories of {raw_dir}. "
            f"Expected classes: {class_names}"
        )

    print(f"\n  Total samples: {len(arrays)}")
    train, val, test = _split(arrays, labels, seed=seed)
    print(f"  Train: {len(train[0])}, Val: {len(val[0])}, Test: {len(test[0])}")

    return train, val, test, class_names


if __name__ == "__main__":
    train, val, test, names = build_dataset()
    print(f"\nClass names: {names}")
    print(f"X_train shape: {train[0].shape}, y_train shape: {train[1].shape}")
    print(f"X_val shape:   {val[0].shape},   y_val shape:   {val[1].shape}")
    print(f"X_test shape:  {test[0].shape},  y_test shape:  {test[1].shape}")
