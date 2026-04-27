"""
Dataset health-check and audit utility.

Scans data/raw_triggers/{class}/ directories and reports:
  - clip count per class
  - total / min / max / avg duration per class
  - classes below the 20-clip target

Usage:
    c:/python314/python.exe scripts/audit_dataset.py
    c:/python314/python.exe scripts/audit_dataset.py --target 15
"""

import argparse
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_triggers"
VALID_CLASSES = ["siren", "doorbell", "alarm_clock", "name_call"]


def get_wav_duration(path: Path) -> float:
    """Return duration in seconds of a WAV file."""
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate == 0:
                return 0.0
            return frames / float(rate)
    except Exception:
        return 0.0


def audit(target: int) -> int:
    if not RAW_DIR.exists():
        print(f"Directory not found: {RAW_DIR}")
        print("No training data collected yet.")
        return 1

    print("=" * 65)
    print("  Dataset Audit Report")
    print("=" * 65)
    print()

    all_ok = True
    total_clips = 0

    for cls in VALID_CLASSES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.exists():
            print(f"  {cls:15s} | NOT FOUND (directory missing)")
            all_ok = False
            continue

        wavs = sorted(cls_dir.glob("*.wav"))
        count = len(wavs)
        total_clips += count

        if count == 0:
            print(f"  {cls:15s} | 0 clips (empty)")
            all_ok = False
            continue

        durations = [get_wav_duration(w) for w in wavs]
        durations = [d for d in durations if d > 0]

        if durations:
            min_d = min(durations)
            max_d = max(durations)
            avg_d = sum(durations) / len(durations)
            total_d = sum(durations)
        else:
            min_d = max_d = avg_d = total_d = 0.0

        status = "✓" if count >= target else f"NEED {target - count} MORE"
        print(
            f"  {cls:15s} | {count:3d} clips | "
            f"dur: {total_d:6.1f}s total, {min_d:.1f}-{max_d:.1f}s range, {avg_d:.1f}s avg | "
            f"{status}"
        )

        if count < target:
            all_ok = False

    print()
    print(f"  Total clips: {total_clips}")
    print(f"  Target per class: {target}")
    print()

    if all_ok:
        print("  ✓ ALL CLASSES MEET TARGET")
        return 0
    else:
        print("  ✗ Some classes below target — collect more data")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit training dataset health")
    parser.add_argument(
        "--target",
        type=int,
        default=20,
        help="Minimum clips per class (default: 20)",
    )
    args = parser.parse_args()
    return audit(target=args.target)


if __name__ == "__main__":
    raise SystemExit(main())
