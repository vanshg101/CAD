"""
Full end-to-end pipeline: Gatekeeper → Inference → Mapper → Display.

Single entry point that wires all components together.

Usage:
    c:/python314/python.exe scripts/run_pipeline.py
    c:/python314/python.exe scripts/run_pipeline.py --duration 120
    c:/python314/python.exe scripts/run_pipeline.py --duration 60 --no-ui
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gatekeeper.pipeline import load_config_from_env_and_args, GatekeeperPipeline
from inference.worker import InferenceWorker, PredictionEvent
from feedback.mapper import map_prediction, load_config
from feedback.logger import EventLogger


def main() -> int:
    parser = argparse.ArgumentParser(description="Full sound-to-feedback pipeline")
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument(
        "--model", type=str, default="data/models/sound_classifier.tflite",
        help="Path to TFLite model",
    )
    parser.add_argument(
        "--class-names-file", type=str, default="data/models/class_names.txt",
    )
    parser.add_argument(
        "--config", type=str, default="config.json",
        help="Path to class→pattern mapping config",
    )
    parser.add_argument(
        "--no-ui", action="store_true",
        help="Console-only mode (no tkinter window)",
    )
    parser.add_argument(
        "--no-delete", action="store_true",
        help="Keep temp WAV files after inference",
    )
    parser.add_argument(
        "--ble", action="store_true",
        help="Enable BLE output to ESP32 (requires bleak)",
    )

    args, remaining = parser.parse_known_args()

    # Validate model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Run training and export first.")
        return 1

    # Load class names
    names_path = Path(args.class_names_file)
    if names_path.exists():
        class_names = names_path.read_text(encoding="utf-8").strip().split("\n")
    else:
        class_names = ["siren", "doorbell", "alarm_clock", "name_call"]
        print(f"WARNING: {names_path} not found, using defaults: {class_names}")

    # Load feedback config
    fb_config = load_config(Path(args.config))

    # Logger
    logger = EventLogger()

    # Display (tkinter or console)
    display = None
    if not args.no_ui:
        try:
            from feedback.display import FeedbackDisplay
            display = FeedbackDisplay(config_path=Path(args.config))
        except Exception as e:
            print(f"WARNING: Could not create display window: {e}")
            print("Falling back to console mode.")

    # BLE bridge
    ble_bridge = None
    if args.ble:
        try:
            from ble.bridge import BLEBridgeSync
            ble_bridge = BLEBridgeSync()
            if not ble_bridge.connect():
                print("WARNING: BLE connection failed — continuing without BLE")
                ble_bridge = None
        except Exception as e:
            print(f"WARNING: BLE setup failed: {e}")
            ble_bridge = None

    def on_prediction(event: PredictionEvent) -> None:
        """Handle each prediction: log, display, and print."""
        # Map to feedback config
        mapping = map_prediction(event.predicted_class, fb_config)

        # Log event
        logger.log(
            event_id=event.event_id,
            trigger_start_time=event.timestamp,
            clip_duration=event.clip_duration_s,
            predicted_class=event.predicted_class,
            confidence=event.confidence,
            inference_ms=event.inference_ms,
            ui_action=mapping["pattern"],
            deletion_status="deleted" if not args.no_delete else "kept",
        )

        # Console output
        print(
            f"  [{event.predicted_class.upper():>12s}] "
            f"conf={event.confidence:.1%}  "
            f"pattern={mapping['pattern']}  "
            f"latency={event.inference_ms:.0f}ms"
        )

        # Push to display
        if display is not None:
            display.push_event(event)

        # Send via BLE
        if ble_bridge is not None:
            ble_bridge.send(event.predicted_class)

    # Set up gatekeeper args
    sys.argv = [sys.argv[0], "--duration", str(args.duration)] + remaining
    cfg, duration = load_config_from_env_and_args()

    # Queues
    inference_q: queue.Queue[str] = queue.Queue(maxsize=32)

    # Inference worker
    worker = InferenceWorker(
        tflite_path=model_path,
        class_names=class_names,
        input_queue=inference_q,
        output_callback=on_prediction,
        auto_delete=not args.no_delete,
    )

    # Gatekeeper
    pipeline = GatekeeperPipeline(cfg, inference_queue=inference_q)

    print("=" * 55)
    print("  Sound-to-Feedback Pipeline")
    print(f"  Duration: {duration}s  |  Model: {model_path}")
    print(f"  Classes: {class_names}")
    print(f"  UI: {'tkinter' if display else 'console only'}")
    print(f"  BLE: {'connected' if ble_bridge else 'off'}")
    print("=" * 55)
    print()

    worker.start()

    def run_gatekeeper():
        try:
            pipeline.run(duration_s=duration)
        except KeyboardInterrupt:
            pass
        finally:
            inference_q.join()
            worker.stop(timeout=5.0)
            if display is not None:
                display.stop()

    if display is not None:
        # Gatekeeper must run in a background thread because
        # tkinter mainloop must run on the main thread.
        gk_thread = threading.Thread(target=run_gatekeeper, daemon=True)
        gk_thread.start()
        try:
            display.run()  # blocks on main thread
        except KeyboardInterrupt:
            pass
        finally:
            worker.stop(timeout=2.0)
    else:
        # Console-only mode
        try:
            run_gatekeeper()
        except KeyboardInterrupt:
            print("\nInterrupted.")

    if ble_bridge is not None:
        ble_bridge.disconnect()

    print("\nPipeline stopped. Check logs/events.jsonl for event history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
