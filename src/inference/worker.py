"""
Inference worker — consumes WAV file paths from a queue, runs TFLite
model inference, and emits prediction events.

Runs as a daemon thread alongside the gatekeeper. The audio callback
is never blocked by inference work.

Architecture note: the output_callback is a simple callable so that
downstream consumers (console printer, tkinter UI, or future BLE sender)
can all plug in without changing this module.
"""

import json
import time
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOUNDS_JSON = Path("sounds.json")


@dataclass
class PredictionEvent:
    """Result of a single inference run."""
    event_id: int
    predicted_class: str
    confidence: float
    timestamp: float          # time.time() when inference completed
    inference_ms: float       # wall-clock inference duration in ms
    wav_path: str             # source WAV (may be deleted after)
    clip_duration_s: float    # WAV duration in seconds
    all_scores: dict[str, float]  # class → confidence mapping


class InferenceWorker:
    """
    Thread-safe TFLite inference consumer.

    Reads WAV paths from `input_queue`, converts to spectrogram,
    runs the model, and calls `output_callback` with a PredictionEvent.
    """

    def __init__(
        self,
        tflite_path: str | Path,
        class_names: list[str],
        input_queue: "queue.Queue[str | Path]",
        output_callback: "callable",
        confidence_threshold: float = 0.60,
        auto_review_threshold: float = 0.95,
        auto_delete: bool = True,
        sounds_json: Path = SOUNDS_JSON,
        review_dir: Path | None = None,
    ):
        self.tflite_path = Path(tflite_path)
        self.class_names = list(class_names)
        self.input_queue = input_queue
        self.output_callback = output_callback
        self.confidence_threshold = confidence_threshold
        self.auto_review_threshold = auto_review_threshold
        self.sounds_json = sounds_json
        self.auto_delete = auto_delete
        self.review_dir = review_dir or Path("data/review")

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="inference-worker")
        self._event_counter = 0
        self._model_version = self._read_model_version()

        # Lazy-load interpreter
        self._interpreter = None
        self._input_details = None
        self._output_details = None

    def _read_model_version(self) -> int:
        """Read current model_version from sounds.json."""
        try:
            with open(self.sounds_json, "r", encoding="utf-8") as f:
                return json.load(f).get("model_version", 0)
        except Exception:
            return 0

    def _check_hot_reload(self) -> None:
        """Reload model if sounds.json model_version has changed."""
        current = self._read_model_version()
        if current != self._model_version:
            print(f"[InferenceWorker] Model version changed ({self._model_version} -> {current}), reloading...")
            self._model_version = current
            try:
                names_path = self.tflite_path.parent / "class_names.txt"
                if names_path.exists():
                    self.class_names = names_path.read_text(encoding="utf-8").strip().split("\n")
                    print(f"[InferenceWorker] Updated classes: {self.class_names}")
            except Exception:
                pass
            self._load_model()

    def _save_for_review(self, wav_path: Path, class_name: str, confidence: float) -> None:
        """Copy high-confidence clip to review folder for human approval."""
        import shutil
        cls_review = self.review_dir / class_name
        cls_review.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        dest = cls_review / f"{class_name}_{ts}_{int(confidence*100)}pct.wav"
        try:
            shutil.copy2(str(wav_path), str(dest))
            print(f"[AutoReview] Saved for review: {dest.name} ({confidence:.1%})")
        except Exception as e:
            print(f"[AutoReview] Could not save {wav_path.name}: {e}")

    def _load_model(self) -> None:
        """Load TFLite interpreter (called once on first inference)."""
        # Import here so Python 3.14 runtime can still import this module
        # without TensorFlow installed — we only need tflite_runtime or tf.lite
        try:
            import tflite_runtime.interpreter as tflite
            self._interpreter = tflite.Interpreter(model_path=str(self.tflite_path))
        except ImportError:
            try:
                import ai_edge_litert.interpreter as tflite
                self._interpreter = tflite.Interpreter(model_path=str(self.tflite_path))
            except ImportError:
                import tensorflow as tf
                self._interpreter = tf.lite.Interpreter(model_path=str(self.tflite_path))

        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        print(f"[InferenceWorker] Model loaded from {self.tflite_path}")

    def _infer(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        """Run single inference, return (scores_array, elapsed_ms)."""
        input_data = np.expand_dims(img, axis=0).astype(np.float32)

        t0 = time.perf_counter()
        self._interpreter.set_tensor(self._input_details[0]["index"], input_data)
        self._interpreter.invoke()
        scores = self._interpreter.get_tensor(self._output_details[0]["index"])[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return scores, elapsed_ms

    def _process_one(self, wav_path: Path) -> None:
        """Process a single WAV file through the full pipeline."""
        from brain.spectrogram import wav_to_model_input

        if not wav_path.exists():
            print(f"[InferenceWorker] WAV not found: {wav_path}")
            return

        # Get clip duration
        try:
            import wave
            with wave.open(str(wav_path), "rb") as wf:
                clip_duration = wf.getnframes() / float(wf.getframerate())
        except Exception:
            clip_duration = 0.0

        # Convert to spectrogram
        try:
            img = wav_to_model_input(wav_path)
        except Exception as e:
            print(f"[InferenceWorker] Spectrogram error for {wav_path}: {e}")
            return

        # Run inference
        scores, elapsed_ms = self._infer(img)
        pred_idx = int(np.argmax(scores))
        confidence = float(scores[pred_idx])
        predicted_class = self.class_names[pred_idx] if pred_idx < len(self.class_names) else "unknown"

        self._event_counter += 1

        # Check confidence threshold — drop low-confidence silently
        if confidence < self.confidence_threshold:
            print(
                f"[InferenceWorker] Low confidence: {predicted_class} ({confidence:.1%}) — dropped"
            )
        else:
            event = PredictionEvent(
                event_id=self._event_counter,
                predicted_class=predicted_class,
                confidence=confidence,
                timestamp=time.time(),
                inference_ms=elapsed_ms,
                wav_path=str(wav_path),
                clip_duration_s=clip_duration,
                all_scores={
                    name: float(scores[i])
                    for i, name in enumerate(self.class_names)
                },
            )
            self.output_callback(event)

            # Auto-save high-confidence clips for review
            if confidence >= self.auto_review_threshold:
                self._save_for_review(wav_path, predicted_class, confidence)

        # Cleanup temp file
        if self.auto_delete:
            try:
                wav_path.unlink()
            except Exception as e:
                print(f"[InferenceWorker] Could not delete {wav_path}: {e}")

    def _loop(self) -> None:
        """Main consumer loop — runs in daemon thread."""
        if self._interpreter is None:
            self._load_model()

        reload_counter = 0
        while not self._stop_event.is_set():
            # Periodic hot-reload check (~every 10 idle cycles = ~3s)
            reload_counter += 1
            if reload_counter >= 10:
                reload_counter = 0
                self._check_hot_reload()

            try:
                raw_path = self.input_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            wav_path = Path(raw_path)
            try:
                self._process_one(wav_path)
            except Exception as e:
                print(f"[InferenceWorker] Unexpected error: {e}")
            finally:
                self.input_queue.task_done()

    def start(self) -> None:
        """Start the inference worker thread."""
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal stop and wait for thread to finish."""
        self._stop_event.set()
        self._thread.join(timeout=timeout)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()
