"""
Guided data-collection helper for building the training dataset.

For each sound class, runs the gatekeeper pipeline for a configurable window
and moves all captured WAVs into `data/raw_triggers/{class_name}/`.

Usage:
    c:/python314/python.exe scripts/collect_training_data.py --class-name siren --duration 40
    c:/python314/python.exe scripts/collect_training_data.py --class-name name_call --duration 60
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_triggers"
TEMP_DIR = ROOT / "temp_triggers"
GATEKEEPER_SCRIPT = ROOT / "scripts" / "run_gatekeeper.py"

VALID_CLASSES = ["siren", "doorbell", "alarm_clock", "name_call"]

# Per-class sensible defaults (user can override with --extra-args)
CLASS_GATEKEEPER_ARGS: dict[str, list[str]] = {
    "siren": [
        "--trigger-multiplier", "1.5",
        "--min-trigger-rms-delta", "0.0002",
        "--trigger-consecutive-blocks", "1",
        "--trigger-cooldown-seconds", "0.8",
    ],
    "doorbell": [
        "--trigger-multiplier", "1.5",
        "--min-trigger-rms-delta", "0.0004",
        "--trigger-consecutive-blocks", "1",
        "--trigger-cooldown-seconds", "1.0",
    ],
    "alarm_clock": [
        "--trigger-multiplier", "1.5",
        "--min-trigger-rms-delta", "0.0003",
        "--trigger-consecutive-blocks", "1",
        "--trigger-cooldown-seconds", "0.8",
    ],
    "name_call": [
        "--trigger-multiplier", "2.0",
        "--min-trigger-rms-delta", "0.0008",
        "--trigger-consecutive-blocks", "2",
        "--trigger-cooldown-seconds", "1.5",
    ],
}


def list_wavs(directory: Path) -> set[str]:
    if not directory.exists():
        return set()
    return {p.name for p in directory.glob("*.wav")}


def run_collection(class_name: str, duration: int, extra_args: list[str]) -> int:
    dest = RAW_DIR / class_name
    dest.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    existing = len(list(dest.glob("*.wav")))
    print("=" * 60)
    print(f"  Data Collection: {class_name.upper()}")
    print(f"  Existing clips: {existing}")
    print(f"  Recording window: {duration}s")
    print(f"  Destination: {dest}")
    print("=" * 60)
    print()
    print(f"  Instructions:")
    print(f"    1) After the gatekeeper starts, play or produce")
    print(f"       '{class_name}' sounds repeatedly near the mic.")
    print(f"    2) Leave 2-3 seconds of silence between events.")
    print(f"    3) Try to get ~20 separate events.")
    print()
    print("  Starting in 5 seconds...")
    time.sleep(5)

    before = list_wavs(TEMP_DIR)

    cmd = [sys.executable, str(GATEKEEPER_SCRIPT), "--duration", str(duration)]
    cmd.extend(CLASS_GATEKEEPER_ARGS.get(class_name, []))
    cmd.extend(extra_args)

    print(f"  Command: {' '.join(cmd)}")
    print()

    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.stderr.strip():
        print("STDERR:")
        print(proc.stderr)

    if proc.returncode != 0:
        print(f"ERROR: gatekeeper exited with code {proc.returncode}")
        return proc.returncode

    # Move new WAVs to class directory
    after = list_wavs(TEMP_DIR)
    new_files = sorted(after - before)

    moved = 0
    for name in new_files:
        src = TEMP_DIR / name
        dst = dest / name
        try:
            shutil.move(str(src), str(dst))
            moved += 1
        except Exception as e:
            print(f"  WARN: could not move {name}: {e}")

    total = len(list(dest.glob("*.wav")))
    print()
    print(f"  Result: {moved} new clips moved to {dest}")
    print(f"  Total clips for '{class_name}': {total}")

    if total < 20:
        print(f"  NOTE: still need {20 - total} more clips to reach target of 20")
    else:
        print(f"  ✓ Target of 20 clips reached!")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Guided training data collection per sound class"
    )
    parser.add_argument(
        "--class-name",
        choices=VALID_CLASSES,
        required=True,
        help="Sound class to collect data for",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Recording window in seconds (default: 60)",
    )
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Pass-through args for run_gatekeeper.py",
    )
    args = parser.parse_args()

    return run_collection(
        class_name=args.class_name,
        duration=args.duration,
        extra_args=args.extra_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
