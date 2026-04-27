import argparse
import re
import subprocess
import sys
import time
from pathlib import Path


SCENARIO_DEFAULTS = {
    "siren": {"expected_events": 5, "min_captures": 4, "duration": 30},
    "wake_word": {"expected_events": 10, "min_captures": 8, "duration": 45},
}

SCENARIO_GATEKEEPER_ARGS = {
    # Siren bursts need a less strict trigger profile than quiet-room defaults.
    "siren": [
        "--trigger-multiplier",
        "1.9",
        "--min-trigger-rms-delta",
        "0.0006",
        "--trigger-consecutive-blocks",
        "2",
        "--trigger-cooldown-seconds",
        "1.2",
    ],
    "wake_word": [
        "--trigger-multiplier",
        "2.0",
        "--min-trigger-rms-delta",
        "0.0008",
        "--trigger-consecutive-blocks",
        "2",
        "--trigger-cooldown-seconds",
        "1.5",
    ],
}


def list_wavs(temp_dir: Path) -> set[str]:
    if not temp_dir.exists():
        return set()
    return {p.name for p in temp_dir.glob("*.wav")}


def parse_summary(stdout: str) -> tuple[int, int] | None:
    match = re.search(r"Summary \| triggers=(\d+) saved=(\d+)", stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def run_capture_report(
    scenario: str,
    duration: int,
    min_captures: int,
    temp_dir: Path,
    use_default_tuning: bool,
    extra_args: list[str],
) -> int:
    defaults = SCENARIO_DEFAULTS[scenario]
    expected_events = defaults["expected_events"]

    print(f"Phase 1 capture validation | scenario={scenario}")
    print(f"Expected performed events: {expected_events}")
    print(f"Pass threshold: >= {min_captures} captures")
    print(f"Recording duration: {duration}s")
    print(f"Temp dir: {temp_dir}")
    print("Start the sound events after the capture starts.")
    print("Starting in 3 seconds...")
    time.sleep(3)

    before = list_wavs(temp_dir)
    script_path = Path(__file__).resolve().parent / "run_gatekeeper.py"
    cmd = [sys.executable, str(script_path), "--duration", str(duration)]
    if use_default_tuning:
        cmd.extend(SCENARIO_GATEKEEPER_ARGS[scenario])
    cmd.extend(extra_args)

    print("Command:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)

    print(proc.stdout)
    if proc.stderr.strip():
        print("STDERR:")
        print(proc.stderr)

    if proc.returncode != 0:
        print(f"FAIL: gatekeeper exited with code {proc.returncode}")
        return proc.returncode

    after = list_wavs(temp_dir)
    new_files = sorted(after - before)
    new_count = len(new_files)

    parsed = parse_summary(proc.stdout)
    if parsed is None:
        print("WARN: could not parse summary line from gatekeeper output")
        trigger_count = -1
        saved_count = -1
    else:
        trigger_count, saved_count = parsed

    print("Capture summary:")
    print(f"- New files: {new_count}")
    print(f"- Gatekeeper triggers: {trigger_count}")
    print(f"- Gatekeeper saved: {saved_count}")

    if new_files:
        print("New files:")
        for name in new_files:
            print(f"- {name}")

    if new_count >= min_captures:
        print("PASS: capture count meets threshold")
        return 0

    print("FAIL: capture count below threshold")
    print("Tip: increase event loudness/proximity or reduce trigger strictness slightly.")
    return 4


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 siren/wake-word capture validation")
    parser.add_argument("--scenario", choices=["siren", "wake_word"], required=True)
    parser.add_argument("--duration", type=int, default=None)
    parser.add_argument("--min-captures", type=int, default=None)
    parser.add_argument("--temp-dir", type=str, default="temp_triggers")
    parser.add_argument(
        "--no-default-tuning",
        action="store_true",
        help="Disable scenario-specific gatekeeper tuning args",
    )
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Pass-through args for run_gatekeeper.py",
    )
    args = parser.parse_args()

    defaults = SCENARIO_DEFAULTS[args.scenario]
    duration = args.duration if args.duration is not None else defaults["duration"]
    min_captures = args.min_captures if args.min_captures is not None else defaults["min_captures"]

    return run_capture_report(
        scenario=args.scenario,
        duration=duration,
        min_captures=min_captures,
        temp_dir=Path(args.temp_dir),
        use_default_tuning=not args.no_default_tuning,
        extra_args=args.extra_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
