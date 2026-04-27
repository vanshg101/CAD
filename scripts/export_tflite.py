"""
Convert trained .h5 model to TFLite format.

Usage (must use Python 3.11 venv with TensorFlow):
    .venv311/Scripts/python.exe scripts/export_tflite.py
    .venv311/Scripts/python.exe scripts/export_tflite.py --h5-path data/models/sound_classifier.h5
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Export .h5 model to TFLite")
    parser.add_argument(
        "--h5-path", type=str, default="data/models/sound_classifier.h5"
    )
    parser.add_argument(
        "--tflite-path", type=str, default="data/models/sound_classifier.tflite"
    )
    parser.add_argument(
        "--test-wav", type=str, default=None,
        help="Optional: path to a WAV file for sanity inference test"
    )
    args = parser.parse_args()

    h5_path = Path(args.h5_path)
    tflite_path = Path(args.tflite_path)

    # Auto-detect .keras or .h5
    keras_path = h5_path.with_suffix(".keras")
    if keras_path.exists():
        model_src = keras_path
    elif h5_path.exists():
        model_src = h5_path
    else:
        print(f"ERROR: Model not found at {keras_path} or {h5_path}")
        print("Run training first: .venv311/Scripts/python.exe scripts/run_training.py")
        return 1

    print("Loading TensorFlow...")
    import tensorflow as tf

    # ---- Load model ----
    print(f"Loading model from {model_src}...")
    model = tf.keras.models.load_model(str(model_src))

    # ---- Convert to TFLite ----
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic range quantization
    tflite_model = converter.convert()

    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(tflite_model)
    size_kb = len(tflite_model) / 1024
    print(f"TFLite model saved to {tflite_path} ({size_kb:.1f} KB)")

    # ---- Sanity check ----
    print("\nRunning sanity check...")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"  Input shape:  {input_details[0]['shape']}")
    print(f"  Input dtype:  {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")

    # Load class names
    names_path = h5_path.parent / "class_names.txt"
    if names_path.exists():
        class_names = names_path.read_text(encoding="utf-8").strip().split("\n")
    else:
        class_names = None
        print("  WARNING: class_names.txt not found — using indices")

    if args.test_wav:
        from brain.spectrogram import wav_to_model_input

        test_wav = Path(args.test_wav)
        if not test_wav.exists():
            print(f"  WARNING: test WAV not found at {test_wav}")
        else:
            print(f"\n  Sanity inference on: {test_wav}")
            img = wav_to_model_input(test_wav)
            input_data = np.expand_dims(img, axis=0).astype(np.float32)
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]["index"])[0]

            pred_idx = int(np.argmax(output))
            confidence = float(output[pred_idx])
            label = class_names[pred_idx] if class_names else str(pred_idx)

            print(f"  Prediction: {label} ({confidence:.2%})")
            print(f"  All scores: {dict(zip(class_names or range(len(output)), [f'{s:.2%}' for s in output]))}")
    else:
        # Quick check with random input
        dummy = np.random.rand(1, 224, 224, 3).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0]
        print(f"  Dummy inference output (random noise): {output}")
        print("  ✓ TFLite model runs successfully")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
