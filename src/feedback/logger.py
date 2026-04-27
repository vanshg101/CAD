"""
JSONL event logger — writes structured event records to logs/events.jsonl.

Each line is a self-contained JSON object with all fields for
post-hoc analysis of false positives, latency, etc.
"""

import json
import threading
from pathlib import Path
from datetime import datetime, timezone


DEFAULT_LOG_PATH = Path("logs/events.jsonl")


class EventLogger:
    """Thread-safe JSONL event logger."""

    def __init__(self, log_path: Path = DEFAULT_LOG_PATH):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(
        self,
        event_id: int,
        trigger_start_time: float,
        clip_duration: float,
        predicted_class: str,
        confidence: float,
        inference_ms: float,
        ui_action: str,
        deletion_status: str,
        **extra,
    ) -> None:
        """Write one event record as a JSON line."""
        record = {
            "event_id": event_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trigger_start_time": trigger_start_time,
            "clip_duration": round(clip_duration, 3),
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "inference_ms": round(inference_ms, 1),
            "ui_action": ui_action,
            "deletion_status": deletion_status,
        }
        record.update(extra)

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
