import argparse
import re
import subprocess
import sys
from pathlib import Path


def run_quiet_validation(duration: int, extra_args: list[str]) -> int:
    script_path = Path(__file__).resolve().parent / "run_gatekeeper.py"
    cmd = [sys.executable, str(script_path), "--duration", str(duration)] + extra_args

    print("Running Phase 1 quiet-room validation")
    print("Command:", " ".join(cmd))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.stderr.strip():
        print("STDERR:")
        print(proc.stderr)

    if proc.returncode != 0:
        print(f"FAIL: gatekeeper exited with code {proc.returncode}")
        return proc.returncode

    match = re.search(r"Summary \| triggers=(\d+) saved=(\d+)", proc.stdout)
    if not match:
        print("FAIL: summary line not found")
        return 2

    triggers = int(match.group(1))
    saved = int(match.group(2))
    print(f"Parsed summary: triggers={triggers}, saved={saved}")

    if triggers <= 1:
        print("PASS: quiet-room false positives are within target (<= 1)")
        return 0

    print("FAIL: quiet-room false positives exceeded target (> 1)")
    print("Tip: increase --trigger-multiplier and --min-trigger-rms-delta, then re-run.")
    return 3


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 validation helper")
    parser.add_argument("--duration", type=int, default=20)
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Pass-through arguments for run_gatekeeper.py, example: --extra-args --trigger-multiplier 2.8",
    )
    args = parser.parse_args()

    return run_quiet_validation(duration=args.duration, extra_args=args.extra_args)


if __name__ == "__main__":
    raise SystemExit(main())
