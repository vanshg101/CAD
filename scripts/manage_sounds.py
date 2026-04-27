"""
Sound class management CLI.

Add, remove, list sound classes, browse patterns, and assign patterns.

Usage:
    .venv311/Scripts/python.exe scripts/manage_sounds.py list
    .venv311/Scripts/python.exe scripts/manage_sounds.py add --name car_horn
    .venv311/Scripts/python.exe scripts/manage_sounds.py remove --name car_horn
    .venv311/Scripts/python.exe scripts/manage_sounds.py retrain
    .venv311/Scripts/python.exe scripts/manage_sounds.py patterns
    .venv311/Scripts/python.exe scripts/manage_sounds.py patterns --urgency critical
    .venv311/Scripts/python.exe scripts/manage_sounds.py set-pattern --name siren --pattern 3
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SOUNDS_JSON = ROOT / "sounds.json"
PATTERNS_CATALOG = ROOT / "patterns_catalog.json"
RAW_DIR = ROOT / "data" / "raw_triggers"
SPEC_DIR = ROOT / "data" / "spectrograms"
GATEKEEPER_SCRIPT = ROOT / "scripts" / "run_gatekeeper.py"
TRAINING_SCRIPT = ROOT / "scripts" / "run_training.py"
EXPORT_SCRIPT = ROOT / "scripts" / "export_tflite.py"

DEFAULT_COLLECT_ARGS = [
    "--trigger-multiplier", "1.5",
    "--min-trigger-rms-delta", "0.0003",
    "--trigger-consecutive-blocks", "1",
    "--trigger-cooldown-seconds", "1.0",
]

DEFAULT_PATTERN_ID = 17  # Green Pulse + Gentle (safe default for new classes)


def load_sounds() -> dict:
    if SOUNDS_JSON.exists():
        with open(SOUNDS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"classes": {}, "model_version": 0, "min_clips_to_train": 15}


def save_sounds(data: dict) -> None:
    with open(SOUNDS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Updated {SOUNDS_JSON}")


def load_catalog() -> dict:
    if PATTERNS_CATALOG.exists():
        with open(PATTERNS_CATALOG, "r", encoding="utf-8") as f:
            return json.load(f).get("patterns", {})
    return {}


def next_id(sounds: dict) -> int:
    used = {cls["id"] for cls in sounds["classes"].values()}
    c = 1
    while c in used:
        c += 1
    return c


def list_wavs(d: Path) -> list[Path]:
    return sorted(d.glob("*.wav")) if d.exists() else []


# ─── Commands ───────────────────────────────────────────────

def cmd_list(sounds: dict) -> int:
    classes = sounds.get("classes", {})
    catalog = load_catalog()

    if not classes:
        print("  No sound classes registered.")
        return 0

    print(f"  {'Name':18s} {'ID':>3s} {'Clips':>6s} {'Pat#':>5s}  Pattern Name")
    print("  " + "─" * 75)

    for name, cfg in sorted(classes.items(), key=lambda x: x[1]["id"]):
        clip_count = len(list_wavs(RAW_DIR / name))
        pid = cfg.get("pattern_id", "?")
        pat = catalog.get(str(pid), {})
        pat_name = pat.get("name", "unknown") if pat else "unknown"
        print(f"  {name:18s} {cfg['id']:>3d} {clip_count:>6d} {str(pid):>5s}  {pat_name}")

    print(f"\n  Total: {len(classes)} classes  |  Model v{sounds.get('model_version', '?')}")
    return 0


def cmd_patterns(urgency_filter: str | None = None) -> int:
    catalog = load_catalog()
    if not catalog:
        print("  No patterns found. Ensure patterns_catalog.json exists.")
        return 1

    print(f"  {'ID':>3s}  {'Urgency':9s}  Name")
    print("  " + "─" * 60)

    for pid in sorted(catalog.keys(), key=int):
        pat = catalog[pid]
        urg = pat.get("urgency", "?")
        if urgency_filter and urg != urgency_filter:
            continue
        print(f"  {pid:>3s}  {urg:9s}  {pat['name']}")

    print(f"\n  Total: {len(catalog)} patterns")
    print("  Filter by urgency: --urgency critical|high|medium|low|info|none")
    return 0


def cmd_set_pattern(sounds: dict, name: str, pattern_id: int) -> int:
    name = name.lower().strip().replace(" ", "_").replace("-", "_")
    catalog = load_catalog()

    if name not in sounds.get("classes", {}):
        print(f"  Class '{name}' not found. Use 'list' to see classes.")
        return 1

    if str(pattern_id) not in catalog:
        print(f"  Pattern ID {pattern_id} not found in catalog. Use 'patterns' to browse.")
        return 1

    old_pid = sounds["classes"][name].get("pattern_id", "?")
    sounds["classes"][name]["pattern_id"] = pattern_id
    save_sounds(sounds)

    pat = catalog[str(pattern_id)]
    print(f"  {name}: pattern {old_pid} → {pattern_id}")
    print(f"  New pattern: {pat['name']}")
    return 0


def cmd_add(sounds: dict, name: str, duration: int, target_clips: int, skip_record: bool) -> int:
    name = name.lower().strip().replace(" ", "_").replace("-", "_")

    if name in sounds.get("classes", {}):
        print(f"  Class '{name}' already exists (ID={sounds['classes'][name]['id']})")
        return 1

    cls_dir = RAW_DIR / name
    cls_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Adding new class: {name}")

    if not skip_record:
        print(f"\n  Recording phase — produce '{name}' sounds ~{target_clips} times")
        print(f"  Duration: {duration}s")
        print("  Starting in 5 seconds...")
        time.sleep(5)

        temp_dir = ROOT / "temp_triggers"
        temp_dir.mkdir(parents=True, exist_ok=True)
        before = {p.name for p in temp_dir.glob("*.wav")}

        cmd = [sys.executable, str(GATEKEEPER_SCRIPT), "--duration", str(duration)] + DEFAULT_COLLECT_ARGS
        print(f"  Command: {' '.join(cmd)}\n")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout)
        if proc.stderr.strip():
            for line in proc.stderr.strip().split("\n"):
                if "error" in line.lower():
                    print(f"  STDERR: {line}")

        after = {p.name for p in temp_dir.glob("*.wav")}
        new_files = sorted(after - before)
        moved = 0
        for fname in new_files:
            try:
                shutil.move(str(temp_dir / fname), str(cls_dir / fname))
                moved += 1
            except Exception as e:
                print(f"  WARN: could not move {fname}: {e}")

        total = len(list_wavs(cls_dir))
        print(f"\n  Moved {moved} clips → {cls_dir}")
        print(f"  Total clips for '{name}': {total}")
    else:
        total = len(list_wavs(cls_dir))
        print(f"  Skipped recording. Existing clips: {total}")

    new_id = next_id(sounds)
    sounds.setdefault("classes", {})[name] = {
        "id": new_id,
        "pattern_id": DEFAULT_PATTERN_ID,
    }
    save_sounds(sounds)
    print(f"  Registered '{name}' with ID={new_id}, default pattern={DEFAULT_PATTERN_ID}")
    print(f"  TIP: Use 'set-pattern --name {name} --pattern <ID>' to assign feedback")

    min_clips = sounds.get("min_clips_to_train", 15)
    if total >= min_clips:
        print(f"\n  Auto-retraining with {total} clips...")
        return cmd_retrain(sounds)
    else:
        print(f"\n  Only {total} clips (need {min_clips}). Skipping auto-retrain.")
        return 0


def cmd_remove(sounds: dict, name: str) -> int:
    name = name.lower().strip().replace(" ", "_").replace("-", "_")
    if name not in sounds.get("classes", {}):
        print(f"  Class '{name}' not found.")
        return 1

    removed_id = sounds["classes"][name]["id"]
    del sounds["classes"][name]
    save_sounds(sounds)
    print(f"  Removed '{name}' (ID={removed_id})")

    for d in [RAW_DIR / name, SPEC_DIR / name]:
        if d.exists():
            shutil.rmtree(d)
            print(f"  Deleted {d}")

    if sounds["classes"]:
        return cmd_retrain(sounds)
    else:
        print("  No classes left.")
        return 0


def cmd_retrain(sounds: dict) -> int:
    classes = sounds.get("classes", {})
    if not classes:
        print("  No classes registered.")
        return 1

    print(f"\n  Retraining with {len(classes)} classes: {list(classes.keys())}")
    result = subprocess.run([sys.executable, str(TRAINING_SCRIPT)])
    if result.returncode != 0:
        print(f"  Training failed (exit {result.returncode})")
        return result.returncode

    sounds["model_version"] = sounds.get("model_version", 0) + 1
    save_sounds(sounds)
    print(f"\n  ✓ Retrained. Version: {sounds['model_version']}")
    return 0


# ─── Main ───────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Sound class manager")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all sound classes and their patterns")

    add_p = sub.add_parser("add", help="Add new sound class")
    add_p.add_argument("--name", required=True)
    add_p.add_argument("--duration", type=int, default=90)
    add_p.add_argument("--clips", type=int, default=20)
    add_p.add_argument("--skip-record", action="store_true")

    rm_p = sub.add_parser("remove", help="Remove a sound class")
    rm_p.add_argument("--name", required=True)

    sub.add_parser("retrain", help="Retrain model with current classes")

    pat_p = sub.add_parser("patterns", help="Browse all 50 feedback patterns")
    pat_p.add_argument("--urgency", type=str, default=None,
                       help="Filter: critical|high|medium|low|info|none")

    sp = sub.add_parser("set-pattern", help="Assign a pattern to a sound class")
    sp.add_argument("--name", required=True, help="Sound class name")
    sp.add_argument("--pattern", type=int, required=True, help="Pattern ID (1-50)")

    args = parser.parse_args()
    sounds = load_sounds()

    if args.command == "list":
        return cmd_list(sounds)
    elif args.command == "add":
        return cmd_add(sounds, args.name, args.duration, args.clips, args.skip_record)
    elif args.command == "remove":
        return cmd_remove(sounds, args.name)
    elif args.command == "retrain":
        return cmd_retrain(sounds)
    elif args.command == "patterns":
        return cmd_patterns(args.urgency)
    elif args.command == "set-pattern":
        return cmd_set_pattern(sounds, args.name, args.pattern)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
