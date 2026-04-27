"""
Simple tkinter display for detected sound events.

Shows an always-on-top window with the detected class name,
confidence, and timestamp. Auto-clears after a configurable timeout.

Architecture: receives PredictionEvent objects via a thread-safe queue
and updates the UI on the main thread using tkinter's after() scheduling.
The queue-based design makes it easy to swap this for a BLE sender later.
"""

import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from feedback.mapper import map_prediction, load_config


# Color palette for different patterns
PATTERN_COLORS = {
    "strobe_red_max": {"bg": "#DC2626", "fg": "#FFFFFF"},
    "pulse_blue_medium": {"bg": "#2563EB", "fg": "#FFFFFF"},
    "amber_double_flash": {"bg": "#D97706", "fg": "#FFFFFF"},
    "white_fast_flash": {"bg": "#F3F4F6", "fg": "#111827"},
    "generic_warning": {"bg": "#6B7280", "fg": "#FFFFFF"},
    "unknown": {"bg": "#374151", "fg": "#9CA3AF"},
}

DEFAULT_COLORS = {"bg": "#1F2937", "fg": "#F9FAFB"}
IDLE_COLORS = {"bg": "#111827", "fg": "#6B7280"}


class FeedbackDisplay:
    """
    Tkinter-based sound event display.

    Call `push_event(event)` from any thread to show a detection.
    Must call `run()` from the main thread (tkinter requirement).
    """

    def __init__(
        self,
        config_path: Path = Path("config.json"),
        display_timeout_s: float = 5.0,
        window_width: int = 420,
        window_height: int = 200,
    ):
        self.config = load_config(config_path)
        self.display_timeout_s = display_timeout_s
        self.window_width = window_width
        self.window_height = window_height

        self._event_queue: queue.Queue = queue.Queue()
        self._root: tk.Tk | None = None
        self._label_class: tk.Label | None = None
        self._label_confidence: tk.Label | None = None
        self._label_time: tk.Label | None = None
        self._label_pattern: tk.Label | None = None
        self._clear_job = None

    def push_event(self, event) -> None:
        """Thread-safe: push a PredictionEvent for display."""
        self._event_queue.put(event)

    def _build_ui(self) -> None:
        """Build the tkinter window."""
        self._root = tk.Tk()
        self._root.title("Sound Detector")
        self._root.geometry(f"{self.window_width}x{self.window_height}")
        self._root.attributes("-topmost", True)
        self._root.configure(bg=IDLE_COLORS["bg"])
        self._root.resizable(False, False)

        # Class name (big text)
        self._label_class = tk.Label(
            self._root,
            text="Listening...",
            font=("Segoe UI", 28, "bold"),
            bg=IDLE_COLORS["bg"],
            fg=IDLE_COLORS["fg"],
        )
        self._label_class.pack(pady=(20, 5), fill="x")

        # Confidence
        self._label_confidence = tk.Label(
            self._root,
            text="",
            font=("Segoe UI", 14),
            bg=IDLE_COLORS["bg"],
            fg=IDLE_COLORS["fg"],
        )
        self._label_confidence.pack(fill="x")

        # Pattern info
        self._label_pattern = tk.Label(
            self._root,
            text="",
            font=("Segoe UI", 11),
            bg=IDLE_COLORS["bg"],
            fg=IDLE_COLORS["fg"],
        )
        self._label_pattern.pack(fill="x")

        # Timestamp
        self._label_time = tk.Label(
            self._root,
            text="",
            font=("Segoe UI", 10),
            bg=IDLE_COLORS["bg"],
            fg=IDLE_COLORS["fg"],
        )
        self._label_time.pack(pady=(5, 0), fill="x")

    def _check_queue(self) -> None:
        """Poll the event queue and update display."""
        try:
            while True:
                event = self._event_queue.get_nowait()
                self._show_event(event)
        except queue.Empty:
            pass

        if self._root:
            self._root.after(100, self._check_queue)

    def _show_event(self, event) -> None:
        """Update the display with a new prediction event."""
        # Cancel any pending clear
        if self._clear_job is not None:
            self._root.after_cancel(self._clear_job)

        # Map class to feedback config
        mapping = map_prediction(event.predicted_class, self.config)
        pattern = mapping["pattern"]
        colors = PATTERN_COLORS.get(pattern, DEFAULT_COLORS)

        # Update labels
        self._label_class.config(
            text=event.predicted_class.upper().replace("_", " "),
            bg=colors["bg"],
            fg=colors["fg"],
        )
        self._label_confidence.config(
            text=f"Confidence: {event.confidence:.1%}  |  {event.inference_ms:.0f}ms",
            bg=colors["bg"],
            fg=colors["fg"],
        )
        self._label_pattern.config(
            text=f"Pattern: {pattern}  |  Intensity: {mapping['intensity']}",
            bg=colors["bg"],
            fg=colors["fg"],
        )
        self._label_time.config(
            text=datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S"),
            bg=colors["bg"],
            fg=colors["fg"],
        )
        self._root.configure(bg=colors["bg"])

        # Schedule clear
        timeout_ms = int(self.display_timeout_s * 1000)
        self._clear_job = self._root.after(timeout_ms, self._clear_display)

    def _clear_display(self) -> None:
        """Reset display to idle state."""
        self._label_class.config(
            text="Listening...", bg=IDLE_COLORS["bg"], fg=IDLE_COLORS["fg"]
        )
        self._label_confidence.config(text="", bg=IDLE_COLORS["bg"], fg=IDLE_COLORS["fg"])
        self._label_pattern.config(text="", bg=IDLE_COLORS["bg"], fg=IDLE_COLORS["fg"])
        self._label_time.config(text="", bg=IDLE_COLORS["bg"], fg=IDLE_COLORS["fg"])
        self._root.configure(bg=IDLE_COLORS["bg"])
        self._clear_job = None

    def run(self) -> None:
        """Start the tkinter main loop (must be called from main thread)."""
        self._build_ui()
        self._root.after(100, self._check_queue)
        self._root.mainloop()

    def stop(self) -> None:
        """Stop the display (safe to call from any thread)."""
        if self._root:
            self._root.after(0, self._root.destroy)
