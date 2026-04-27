"""
Console integration test: gatekeeper + inference worker running together.

Captures audio events and prints model predictions to console in real time.

Usage:
    c:/python314/python.exe scripts/run_inference_test.py --duration 30
    c:/python314/python.exe scripts/run_inference_test.py --duration 60 --model data/models/sound_classifier.tflite
"""

import argparse
import queue
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inference.worker import InferenceWorker, PredictionEvent
from gatekeeper.pipeline import load_config_from_env_and_args, GatekeeperPipeline


def print_prediction(event: PredictionEvent) -> None:
    """Console callback for inference results."""
    print(
        f"\n{'=' * 50}\n"
        f"  PREDICTION #{event.event_id}\n"
        f"  Class:      {event.predicted_class}\n"
        f"  Confidence: {event.confidence:.1%}\n"
        f"  Inference:  {event.inference_ms:.0f} ms\n"
        f"  Clip:       {event.clip_duration_s:.2f}s\n"
        f"  Scores:     {event.all_scores}\n"
        f"{'=' * 50}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Integration test: gatekeeper + inference")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument(
        "--model",
        type=str,
        default="data/models/sound_classifier.tflite",
        help="Path to TFLite model",
    )
    parser.add_argument(
        "--class-names-file",
        type=str,
        default="data/models/class_names.txt",
        help="Path to class names file",
    )
    parser.add_argument(
        "--no-delete",
        action="store_true",
        help="Keep temp WAV files after inference (debug mode)",
    )

    # Parse known args only — remaining go to gatekeeper
    args, remaining = parser.parse_known_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Train and export first:")
        print("  .venv311/Scripts/python.exe scripts/run_training.py")
        print("  .venv311/Scripts/python.exe scripts/export_tflite.py")
        return 1

    # Load class names
    names_path = Path(args.class_names_file)
    if names_path.exists():
        class_names = names_path.read_text(encoding="utf-8").strip().split("\n")
    else:
        class_names = ["siren", "doorbell", "alarm_clock", "name_call"]
        print(f"WARNING: {names_path} not found, using defaults: {class_names}")

    # Patch sys.argv so gatekeeper's argparse sees the right args
    sys.argv = [sys.argv[0], "--duration", str(args.duration)] + remaining

    # Set up queues
    inference_q: queue.Queue[str] = queue.Queue(maxsize=32)

    # Gatekeeper config
    cfg, duration = load_config_from_env_and_args()

    # Inference worker
    worker = InferenceWorker(
        tflite_path=model_path,
        class_names=class_names,
        input_queue=inference_q,
        output_callback=print_prediction,
        auto_delete=not args.no_delete,
    )

    # Gatekeeper with inference queue connected
    pipeline = GatekeeperPipeline(cfg, inference_queue=inference_q)

    print(f"Starting integration test for {duration}s...")
    print(f"Model: {model_path}")
    print(f"Classes: {class_names}")
    print("Make sounds near the microphone to trigger predictions.\n")

    worker.start()

    try:
        result = pipeline.run(duration_s=duration)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        result = 0
    finally:
        # Wait for inference queue to drain
        inference_q.join()
        worker.stop(timeout=5.0)

    print("Integration test complete.")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
