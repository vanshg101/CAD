"""
MobileNetV2 2-stage transfer-learning training script.

Stage 1: Frozen backbone, lr=1e-3, trains head only
Stage 2: Unfreeze top 30 layers, lr=1e-5, fine-tunes with augmentation

Reads classes dynamically from sounds.json.
Auto-exports TFLite after training.

Usage:
    .venv311/Scripts/python.exe scripts/run_training.py
    .venv311/Scripts/python.exe scripts/run_training.py --epochs-stage1 15 --epochs-stage2 20
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 sound classifier (2-stage)")
    parser.add_argument("--epochs-stage1", type=int, default=10, help="Epochs with frozen backbone")
    parser.add_argument("--epochs-stage2", type=int, default=15, help="Epochs with fine-tuning")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model-dir", type=str, default="data/models")
    parser.add_argument("--raw-dir", type=str, default="data/raw_triggers")
    parser.add_argument("--spec-dir", type=str, default="data/spectrograms")
    parser.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    parser.add_argument("--no-finetune", action="store_true", help="Skip stage 2 fine-tuning")
    parser.add_argument("--no-export", action="store_true", help="Skip TFLite export after training")
    args = parser.parse_args()

    # Lazy imports
    print("Loading TensorFlow...")
    import tensorflow as tf
    from tensorflow.keras import layers, models  # type: ignore
    from tensorflow.keras.applications import MobileNetV2  # type: ignore

    from brain.dataset import build_dataset
    from brain.augment import augment_spectrogram

    # ---- Build dataset ----
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = build_dataset(
        raw_dir=Path(args.raw_dir),
        spec_dir=Path(args.spec_dir),
    )
    num_classes = len(class_names)
    print(f"\nClasses ({num_classes}): {class_names}")
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # ---- Augment training data ----
    if not args.no_augment:
        print("\nApplying data augmentation (2x expansion)...")
        aug_X = []
        aug_y = []
        for i in range(len(X_train)):
            # Original
            aug_X.append(X_train[i])
            aug_y.append(y_train[i])
            # Augmented copy
            aug_X.append(augment_spectrogram(X_train[i], p=0.8))
            aug_y.append(y_train[i])
        X_train = np.array(aug_X, dtype=np.float32)
        y_train = np.array(aug_y, dtype=np.int32)
        print(f"  Augmented train size: {X_train.shape}")

    # ---- Build model ----
    print("\nBuilding MobileNetV2 model...")
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze all for stage 1

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])

    # ---- Progress callback for GUI ----
    total_epochs = args.epochs_stage1 + (args.epochs_stage2 if not args.no_finetune else 0)

    class ProgressCallback(tf.keras.callbacks.Callback):
        def __init__(self, stage, stage_label, epoch_offset, total):
            self.stage = stage
            self.stage_label = stage_label
            self.epoch_offset = epoch_offset
            self.total = total
        def on_epoch_end(self, epoch, logs=None):
            global_epoch = self.epoch_offset + epoch + 1
            val_acc = logs.get("val_accuracy", 0.0)
            # Machine-readable line for GUI parsing
            print(f"PROGRESS:epoch:{global_epoch}:total:{self.total}:stage:{self.stage_label}:val_acc:{val_acc:.4f}", flush=True)

    # ---- Stage 1: Frozen backbone ----
    print(f"\n{'='*50}")
    print(f"  Stage 1: Frozen backbone ({args.epochs_stage1} epochs, lr=1e-3)")
    print(f"{'='*50}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_s1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        ProgressCallback(1, "frozen", 0, total_epochs),
    ]

    history1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs_stage1,
        batch_size=args.batch_size,
        callbacks=callbacks_s1,
        verbose=1,
    )

    s1_best = max(history1.history.get("val_accuracy", [0.0]))
    print(f"\n  Stage 1 best val accuracy: {s1_best:.4f}")

    # ---- Stage 2: Fine-tune top layers ----
    if not args.no_finetune:
        print(f"\n{'='*50}")
        print(f"  Stage 2: Fine-tuning top 30 layers ({args.epochs_stage2} epochs, lr=1e-5)")
        print(f"{'='*50}")

        # Unfreeze top 30 layers of backbone
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks_s2 = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            ProgressCallback(2, "finetune", args.epochs_stage1, total_epochs),
        ]

        history2 = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs_stage2,
            batch_size=args.batch_size,
            callbacks=callbacks_s2,
            verbose=1,
        )

        s2_best = max(history2.history.get("val_accuracy", [0.0]))
        print(f"\n  Stage 2 best val accuracy: {s2_best:.4f}")

    # ---- Evaluate ----
    print("\nEvaluation on test set:")
    if len(X_test) > 0:
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"  Test loss: {test_loss:.4f}")
        print(f"  Test accuracy: {test_acc:.4f}")

        predictions = model.predict(X_test, verbose=0)
        pred_classes = np.argmax(predictions, axis=1)
        print("\n  Confusion matrix (rows=true, cols=pred):")
        print(f"  {'':15s} " + " ".join(f"{c:>12s}" for c in class_names))
        for true_idx, true_name in enumerate(class_names):
            row = []
            for pred_idx in range(num_classes):
                count = int(np.sum((y_test == true_idx) & (pred_classes == pred_idx)))
                row.append(f"{count:>12d}")
            print(f"  {true_name:15s} " + " ".join(row))
    else:
        print("  (no test samples — skipping evaluation)")

    # ---- Save ----
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "sound_classifier.keras"
    model.save(str(model_path))
    print(f"\nModel saved to {model_path}")

    names_path = model_dir / "class_names.txt"
    names_path.write_text("\n".join(class_names), encoding="utf-8")
    print(f"Class names saved to {names_path}")

    # ---- Auto-export TFLite ----
    if not args.no_export:
        print("\nAuto-exporting TFLite...")
        export_cmd = [sys.executable, str(ROOT / "scripts" / "export_tflite.py")]
        result = subprocess.run(export_cmd)
        if result.returncode != 0:
            print(f"WARNING: TFLite export failed (exit code {result.returncode})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
