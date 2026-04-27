"""
Sound Feedback Manager — Full GUI Application.

Single window with:
  - Sound class management (add, edit pattern, delete, rename)
  - Recording with Start/Stop buttons
  - Training with validation (≥20 clips per class)
  - Live detection display with color, vibration info, confidence
  - Pattern browser with 50 selectable patterns

Usage:
    .venv311/Scripts/python.exe scripts/app.py
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SOUNDS_JSON = ROOT / "sounds.json"
PATTERNS_CATALOG = ROOT / "patterns_catalog.json"
RAW_DIR = ROOT / "data" / "raw_triggers"
SPEC_DIR = ROOT / "data" / "spectrograms"
MODEL_PATH = ROOT / "data" / "models" / "sound_classifier.tflite"
CLASS_NAMES_PATH = ROOT / "data" / "models" / "class_names.txt"
TRAINING_SCRIPT = ROOT / "scripts" / "run_training.py"
GATEKEEPER_SCRIPT = ROOT / "scripts" / "run_gatekeeper.py"
REVIEW_DIR = ROOT / "data" / "review"

# ─── Colors ──────────────────────────────────────────────────
BG_DARK = "#0f172a"
BG_PANEL = "#1e293b"
BG_CARD = "#334155"
BG_INPUT = "#475569"
FG_PRIMARY = "#f8fafc"
FG_SECONDARY = "#94a3b8"
FG_DIM = "#64748b"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#22c55e"
WARNING = "#f59e0b"
DANGER = "#ef4444"
BORDER = "#475569"

# ─── Data Helpers ────────────────────────────────────────────

def load_sounds() -> dict:
    if SOUNDS_JSON.exists():
        with open(SOUNDS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"classes": {}, "model_version": 0, "min_clips_to_train": 15}

def save_sounds(data: dict):
    with open(SOUNDS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_catalog() -> dict:
    if PATTERNS_CATALOG.exists():
        with open(PATTERNS_CATALOG, "r", encoding="utf-8") as f:
            return json.load(f).get("patterns", {})
    return {}

def count_clips(class_name: str) -> int:
    d = RAW_DIR / class_name
    return len(list(d.glob("*.wav"))) if d.exists() else 0

def next_id(sounds: dict) -> int:
    used = {c["id"] for c in sounds["classes"].values()}
    i = 1
    while i in used:
        i += 1
    return i

# ─── Gatekeeper collect args ────────────────────────────────
COLLECT_ARGS = [
    "--trigger-multiplier", "1.5",
    "--min-trigger-rms-delta", "0.0003",
    "--trigger-consecutive-blocks", "1",
    "--trigger-cooldown-seconds", "1.0",
]


class SoundFeedbackApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Sound Feedback Manager")
        self.root.geometry("1080x720")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(900, 600)

        self.sounds = load_sounds()
        self.catalog = load_catalog()

        # State
        self._recording = False
        self._recording_class = None
        self._recording_proc = None
        self._listening = False
        self._gk_pipeline = None
        self._inference_worker = None
        self._inference_q = None
        self._status_text = tk.StringVar(value="Ready")
        self._detection_events = queue.Queue()

        # BLE state
        self._ble_bridge = None
        self._ble_connected = False
        self._ble_status = tk.StringVar(value="BLE: Disconnected")

        self._build_ui()
        self._refresh_class_list()
        self.root.after(200, self._poll_detection)

    # ═══════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ═══════════════════════════════════════════════════════════

    def _build_ui(self):
        # Top bar
        top = tk.Frame(self.root, bg=BG_DARK, height=50)
        top.pack(fill="x", padx=16, pady=(12, 0))
        tk.Label(top, text="🔊 Sound Feedback Manager", font=("Segoe UI", 18, "bold"),
                 bg=BG_DARK, fg=FG_PRIMARY).pack(side="left")
        self._status_label = tk.Label(top, textvariable=self._status_text,
                                       font=("Segoe UI", 11), bg=BG_DARK, fg=FG_SECONDARY)
        self._status_label.pack(side="right")

        # BLE status indicator
        self._ble_indicator = tk.Label(top, textvariable=self._ble_status,
                                        font=("Segoe UI", 10, "bold"), bg=BG_DARK, fg=FG_DIM)
        self._ble_indicator.pack(side="right", padx=(0, 16))

        # Main body: left (class list + actions) | right (detection display)
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=16, pady=12)

        # ── Left panel: Classes ──
        left = tk.Frame(body, bg=BG_PANEL, relief="flat", bd=0)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        # Class panel header
        hdr = tk.Frame(left, bg=BG_PANEL)
        hdr.pack(fill="x", padx=12, pady=(12, 6))
        tk.Label(hdr, text="Sound Classes", font=("Segoe UI", 14, "bold"),
                 bg=BG_PANEL, fg=FG_PRIMARY).pack(side="left")
        self._btn_add = tk.Button(hdr, text="＋ Add New", font=("Segoe UI", 10, "bold"),
                                   bg=ACCENT, fg="white", relief="flat", cursor="hand2",
                                   activebackground=ACCENT_HOVER, activeforeground="white",
                                   command=self._on_add_class, padx=12, pady=4)
        self._btn_add.pack(side="right")

        # Scrollable class list
        list_frame = tk.Frame(left, bg=BG_PANEL)
        list_frame.pack(fill="both", expand=True, padx=8, pady=4)

        canvas = tk.Canvas(list_frame, bg=BG_PANEL, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        self._class_container = tk.Frame(canvas, bg=BG_PANEL)
        self._class_container.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self._class_container, anchor="nw", tags="frame")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig("frame", width=e.width))

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Buttons bar
        btn_bar = tk.Frame(left, bg=BG_PANEL)
        btn_bar.pack(fill="x", padx=12, pady=(4, 12))

        self._btn_train = tk.Button(btn_bar, text="🧠 Train Model", font=("Segoe UI", 11, "bold"),
                                     bg=SUCCESS, fg="white", relief="flat", cursor="hand2",
                                     activebackground="#16a34a", activeforeground="white",
                                     command=self._on_train, padx=16, pady=6)
        self._btn_train.pack(side="left", padx=(0, 8))

        self._btn_review = tk.Button(btn_bar, text="📋 Review", font=("Segoe UI", 11, "bold"),
                                      bg=WARNING, fg="white", relief="flat", cursor="hand2",
                                      activebackground="#d97706", activeforeground="white",
                                      command=self._on_review, padx=16, pady=6)
        self._btn_review.pack(side="left", padx=(0, 8))

        self._btn_listen = tk.Button(btn_bar, text="▶ Start Listening", font=("Segoe UI", 11, "bold"),
                                      bg=ACCENT, fg="white", relief="flat", cursor="hand2",
                                      activebackground=ACCENT_HOVER, activeforeground="white",
                                      command=self._on_toggle_listen, padx=16, pady=6)
        self._btn_listen.pack(side="left")

        self._btn_ble = tk.Button(btn_bar, text="📡 Connect ESP32", font=("Segoe UI", 11, "bold"),
                                   bg="#6366f1", fg="white", relief="flat", cursor="hand2",
                                   activebackground="#4f46e5", activeforeground="white",
                                   command=self._on_toggle_ble, padx=16, pady=6)
        self._btn_ble.pack(side="right")

        # ── Right panel: Detection ──
        right = tk.Frame(body, bg=BG_PANEL, width=360, relief="flat", bd=0)
        right.pack(side="right", fill="both", padx=(8, 0))
        right.pack_propagate(False)

        tk.Label(right, text="Live Detection", font=("Segoe UI", 14, "bold"),
                 bg=BG_PANEL, fg=FG_PRIMARY).pack(padx=12, pady=(12, 6), anchor="w")

        # Detection card
        self._det_frame = tk.Frame(right, bg=BG_CARD, relief="flat", bd=0)
        self._det_frame.pack(fill="x", padx=12, pady=4)

        self._det_class = tk.Label(self._det_frame, text="Waiting...",
                                    font=("Segoe UI", 24, "bold"), bg=BG_CARD, fg=FG_DIM)
        self._det_class.pack(pady=(20, 4))

        self._det_confidence = tk.Label(self._det_frame, text="",
                                         font=("Segoe UI", 13), bg=BG_CARD, fg=FG_SECONDARY)
        self._det_confidence.pack()

        self._det_pattern = tk.Label(self._det_frame, text="",
                                      font=("Segoe UI", 11), bg=BG_CARD, fg=FG_DIM)
        self._det_pattern.pack()

        self._det_vibration = tk.Label(self._det_frame, text="",
                                        font=("Segoe UI", 11), bg=BG_CARD, fg=FG_DIM)
        self._det_vibration.pack()

        self._det_color_box = tk.Frame(self._det_frame, bg=BG_CARD, width=200, height=24)
        self._det_color_box.pack(pady=(6, 4))
        self._det_color_box.pack_propagate(False)
        self._det_color_label = tk.Label(self._det_color_box, text="", font=("Segoe UI", 10),
                                          bg=BG_CARD, fg=FG_DIM)
        self._det_color_label.pack(fill="both", expand=True)

        self._det_time = tk.Label(self._det_frame, text="",
                                   font=("Segoe UI", 10), bg=BG_CARD, fg=FG_DIM)
        self._det_time.pack(pady=(2, 4))

        self._det_latency = tk.Label(self._det_frame, text="",
                                      font=("Segoe UI", 10), bg=BG_CARD, fg=FG_DIM)
        self._det_latency.pack(pady=(0, 16))

        # Detection history
        tk.Label(right, text="Recent Events", font=("Segoe UI", 11, "bold"),
                 bg=BG_PANEL, fg=FG_SECONDARY).pack(padx=12, pady=(12, 4), anchor="w")

        self._history_frame = tk.Frame(right, bg=BG_PANEL)
        self._history_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self._history_list = tk.Listbox(self._history_frame, bg=BG_CARD, fg=FG_SECONDARY,
                                         font=("Consolas", 9), selectbackground=ACCENT,
                                         highlightthickness=0, relief="flat", bd=0)
        self._history_list.pack(fill="both", expand=True)

    # ═══════════════════════════════════════════════════════════
    # CLASS LIST
    # ═══════════════════════════════════════════════════════════

    def _refresh_class_list(self):
        self.sounds = load_sounds()
        for w in self._class_container.winfo_children():
            w.destroy()

        classes = self.sounds.get("classes", {})
        if not classes:
            tk.Label(self._class_container, text="No sound classes yet.\nClick '＋ Add New' to start.",
                     font=("Segoe UI", 11), bg=BG_PANEL, fg=FG_DIM, justify="center"
                     ).pack(pady=40)
            return

        for name, cfg in sorted(classes.items(), key=lambda x: x[1]["id"]):
            self._build_class_card(name, cfg)

    def _build_class_card(self, name: str, cfg: dict):
        pid = cfg.get("pattern_id", "?")
        pat = self.catalog.get(str(pid), {})
        pat_name = pat.get("name", "Unknown")
        pat_color = pat.get("color", [100, 100, 100])
        pat_vib = pat.get("vibration", "?")
        pat_led = pat.get("led", "?")
        clips = count_clips(name)
        clip_ok = clips >= self.sounds.get("min_clips_to_train", 15)

        card = tk.Frame(self._class_container, bg=BG_CARD, relief="flat", bd=0)
        card.pack(fill="x", padx=4, pady=3)

        # Color indicator bar
        hex_color = f"#{pat_color[0]:02x}{pat_color[1]:02x}{pat_color[2]:02x}"
        indicator = tk.Frame(card, bg=hex_color, width=6)
        indicator.pack(side="left", fill="y")

        # Content
        content = tk.Frame(card, bg=BG_CARD)
        content.pack(side="left", fill="both", expand=True, padx=8, pady=6)

        # Row 1: name + clips
        row1 = tk.Frame(content, bg=BG_CARD)
        row1.pack(fill="x")
        tk.Label(row1, text=name.upper().replace("_", " "),
                 font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=FG_PRIMARY).pack(side="left")
        clip_color = SUCCESS if clip_ok else WARNING
        tk.Label(row1, text=f"  {clips} clips", font=("Segoe UI", 10),
                 bg=BG_CARD, fg=clip_color).pack(side="left")
        tk.Label(row1, text=f"ID:{cfg['id']}", font=("Segoe UI", 9),
                 bg=BG_CARD, fg=FG_DIM).pack(side="right")

        # Row 2: pattern info
        row2 = tk.Frame(content, bg=BG_CARD)
        row2.pack(fill="x", pady=(2, 0))
        tk.Label(row2, text=f"Pattern #{pid}: {pat_name}",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=FG_SECONDARY).pack(side="left")

        # Row 3: LED + Vibration
        row3 = tk.Frame(content, bg=BG_CARD)
        row3.pack(fill="x")
        tk.Label(row3, text=f"LED: {pat_led}  |  Vibration: {pat_vib}  |  Color: {hex_color}",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=FG_DIM).pack(side="left")

        # Action buttons
        actions = tk.Frame(card, bg=BG_CARD)
        actions.pack(side="right", padx=6, pady=6)

        tk.Button(actions, text="🔴 Record", font=("Segoe UI", 9), bg=DANGER, fg="white",
                  relief="flat", cursor="hand2", padx=6, pady=2,
                  command=lambda n=name: self._on_record_class(n)).pack(pady=1)
        tk.Button(actions, text="🎨 Pattern", font=("Segoe UI", 9), bg=BG_INPUT, fg=FG_PRIMARY,
                  relief="flat", cursor="hand2", padx=6, pady=2,
                  command=lambda n=name: self._on_change_pattern(n)).pack(pady=1)
        tk.Button(actions, text="🗑 Delete", font=("Segoe UI", 9), bg=BG_INPUT, fg=DANGER,
                  relief="flat", cursor="hand2", padx=6, pady=2,
                  command=lambda n=name: self._on_delete_class(n)).pack(pady=1)

    # ═══════════════════════════════════════════════════════════
    # ACTIONS
    # ═══════════════════════════════════════════════════════════

    def _set_status(self, text: str, color: str = FG_SECONDARY):
        self._status_text.set(text)
        self._status_label.config(fg=color)

    def _on_add_class(self):
        name = simpledialog.askstring("Add Sound Class", "Enter sound name (e.g. car_horn):",
                                       parent=self.root)
        if not name:
            return
        name = name.lower().strip().replace(" ", "_").replace("-", "_")
        if name in self.sounds.get("classes", {}):
            messagebox.showwarning("Exists", f"'{name}' already exists.")
            return

        # Create dir + register
        (RAW_DIR / name).mkdir(parents=True, exist_ok=True)
        new_id = next_id(self.sounds)
        self.sounds.setdefault("classes", {})[name] = {"id": new_id, "pattern_id": 17}
        save_sounds(self.sounds)
        self._refresh_class_list()
        self._set_status(f"Added '{name}' (ID={new_id}). Record clips next!", SUCCESS)

        # Ask to start recording
        if messagebox.askyesno("Record Now?", f"Start recording '{name}' sounds now?"):
            self._on_record_class(name)

    def _on_delete_class(self, name: str):
        clips = count_clips(name)
        msg = f"Delete '{name}' and all {clips} clips?\n\nThis will retrain the model without this class."
        if not messagebox.askyesno("Delete Class", msg):
            return

        if name in self.sounds.get("classes", {}):
            del self.sounds["classes"][name]
            save_sounds(self.sounds)

        for d in [RAW_DIR / name, SPEC_DIR / name]:
            if d.exists():
                shutil.rmtree(d)

        self._refresh_class_list()
        self._set_status(f"Deleted '{name}'. Retrain needed.", WARNING)

        # Auto-retrain if other classes exist
        if self.sounds["classes"] and messagebox.askyesno("Retrain?", "Retrain model without this class?"):
            self._on_train()

    def _on_record_class(self, name: str):
        if self._recording:
            messagebox.showinfo("Busy", "Already recording. Stop first.")
            return
        if self._listening:
            messagebox.showinfo("Busy", "Stop listening first before recording.")
            return

        self._recording = True
        self._recording_class = name
        self._set_status(f"🔴 RECORDING: '{name}' — make sounds near mic...", DANGER)

        # Disable buttons
        self._btn_add.config(state="disabled")
        self._btn_train.config(state="disabled")
        self._btn_listen.config(state="disabled")

        # Add stop button
        self._stop_btn = tk.Button(self._class_container, text="⏹ STOP RECORDING",
                                    font=("Segoe UI", 13, "bold"), bg=DANGER, fg="white",
                                    relief="flat", cursor="hand2", padx=20, pady=8,
                                    command=self._on_stop_recording)
        self._stop_btn.pack(pady=12)

        # Start gatekeeper in background
        temp_dir = ROOT / "temp_triggers"
        temp_dir.mkdir(parents=True, exist_ok=True)
        self._pre_record_files = {p.name for p in temp_dir.glob("*.wav")}

        cmd = [sys.executable, str(GATEKEEPER_SCRIPT), "--duration", "300"] + COLLECT_ARGS
        self._recording_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _on_stop_recording(self):
        if not self._recording:
            return

        # Kill gatekeeper
        if self._recording_proc and self._recording_proc.poll() is None:
            self._recording_proc.terminate()
            try:
                self._recording_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._recording_proc.kill()

        # Move files
        name = self._recording_class
        cls_dir = RAW_DIR / name
        cls_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = ROOT / "temp_triggers"
        after = {p.name for p in temp_dir.glob("*.wav")}
        new_files = sorted(after - self._pre_record_files)
        moved = 0
        for fname in new_files:
            try:
                shutil.move(str(temp_dir / fname), str(cls_dir / fname))
                moved += 1
            except Exception:
                pass

        total = count_clips(name)
        self._recording = False
        self._recording_class = None
        self._recording_proc = None

        # Re-enable buttons
        self._btn_add.config(state="normal")
        self._btn_train.config(state="normal")
        self._btn_listen.config(state="normal")
        if hasattr(self, '_stop_btn'):
            self._stop_btn.destroy()

        self._refresh_class_list()
        min_clips = self.sounds.get("min_clips_to_train", 15)
        if total >= min_clips:
            self._set_status(f"Recorded {moved} clips for '{name}'. Total: {total} ✓", SUCCESS)
        else:
            self._set_status(f"Recorded {moved} clips for '{name}'. Total: {total}/{min_clips}", WARNING)

    def _on_change_pattern(self, name: str):
        """Open pattern selector window."""
        win = tk.Toplevel(self.root)
        win.title(f"Select Pattern for '{name}'")
        win.geometry("500x600")
        win.configure(bg=BG_DARK)
        win.transient(self.root)
        win.grab_set()

        tk.Label(win, text=f"Choose pattern for: {name.upper()}", font=("Segoe UI", 14, "bold"),
                 bg=BG_DARK, fg=FG_PRIMARY).pack(padx=12, pady=(12, 4))

        current_pid = self.sounds["classes"].get(name, {}).get("pattern_id", "?")
        tk.Label(win, text=f"Current pattern: #{current_pid}", font=("Segoe UI", 10),
                 bg=BG_DARK, fg=FG_SECONDARY).pack()

        # Filter bar
        filter_frame = tk.Frame(win, bg=BG_DARK)
        filter_frame.pack(fill="x", padx=12, pady=8)
        tk.Label(filter_frame, text="Filter:", font=("Segoe UI", 10),
                 bg=BG_DARK, fg=FG_SECONDARY).pack(side="left")

        filter_var = tk.StringVar(value="all")
        for urg in ["all", "critical", "high", "medium", "low"]:
            tk.Radiobutton(filter_frame, text=urg.title(), variable=filter_var, value=urg,
                           bg=BG_DARK, fg=FG_SECONDARY, selectcolor=BG_CARD, font=("Segoe UI", 9),
                           activebackground=BG_DARK, activeforeground=FG_PRIMARY,
                           command=lambda: refresh_list()).pack(side="left", padx=4)

        # Pattern list
        list_frame = tk.Frame(win, bg=BG_DARK)
        list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        listbox = tk.Listbox(list_frame, bg=BG_CARD, fg=FG_PRIMARY, font=("Consolas", 10),
                              selectbackground=ACCENT, highlightthickness=0, relief="flat", bd=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=listbox.yview)
        listbox.configure(yscrollcommand=scrollbar.set)
        listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        pattern_ids = []

        def refresh_list():
            listbox.delete(0, tk.END)
            pattern_ids.clear()
            urg_filter = filter_var.get()
            for pid in sorted(self.catalog.keys(), key=int):
                pat = self.catalog[pid]
                if urg_filter != "all" and pat.get("urgency", "") != urg_filter:
                    continue
                marker = " ◄" if str(pid) == str(current_pid) else ""
                listbox.insert(tk.END, f" {pid:>3s}  {pat['name']}{marker}")
                pattern_ids.append(int(pid))

        refresh_list()

        def on_select():
            sel = listbox.curselection()
            if not sel:
                messagebox.showinfo("Select", "Click a pattern first.")
                return
            new_pid = pattern_ids[sel[0]]
            self.sounds["classes"][name]["pattern_id"] = new_pid
            save_sounds(self.sounds)
            self._refresh_class_list()
            pat = self.catalog.get(str(new_pid), {})
            self._set_status(f"'{name}' → Pattern #{new_pid}: {pat.get('name', '?')}", SUCCESS)
            win.destroy()

        tk.Button(win, text="✓ Apply Pattern", font=("Segoe UI", 12, "bold"),
                  bg=ACCENT, fg="white", relief="flat", cursor="hand2",
                  activebackground=ACCENT_HOVER, padx=20, pady=8,
                  command=on_select).pack(pady=(0, 12))

    def _on_review(self):
        """Open review window for auto-collected clips."""
        win = tk.Toplevel(self.root)
        win.title("Review Auto-Collected Clips")
        win.geometry("600x550")
        win.configure(bg=BG_DARK)
        win.transient(self.root)
        win.grab_set()

        tk.Label(win, text="📋 Review Queue", font=("Segoe UI", 16, "bold"),
                 bg=BG_DARK, fg=FG_PRIMARY).pack(padx=12, pady=(12, 4))
        tk.Label(win, text="Clips auto-saved at >95% confidence. Approve to add to training data.",
                 font=("Segoe UI", 9), bg=BG_DARK, fg=FG_DIM).pack(padx=12)

        # Gather review clips
        review_data = {}  # class_name -> [wav_paths]
        if REVIEW_DIR.exists():
            for cls_dir in sorted(REVIEW_DIR.iterdir()):
                if cls_dir.is_dir():
                    wavs = sorted(cls_dir.glob("*.wav"))
                    if wavs:
                        review_data[cls_dir.name] = wavs

        total_clips = sum(len(v) for v in review_data.values())

        summary = tk.Label(win, text=f"Total: {total_clips} clips across {len(review_data)} classes",
                           font=("Segoe UI", 10), bg=BG_DARK, fg=FG_SECONDARY)
        summary.pack(pady=(4, 8))

        if not review_data:
            tk.Label(win, text="No clips to review.\n\nStart listening — clips with >95% confidence\nwill appear here automatically.",
                     font=("Segoe UI", 12), bg=BG_DARK, fg=FG_DIM, justify="center"
                     ).pack(pady=40)
            return

        # Scrollable list
        list_frame = tk.Frame(win, bg=BG_DARK)
        list_frame.pack(fill="both", expand=True, padx=12, pady=4)

        canvas = tk.Canvas(list_frame, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG_DARK)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw", tags="frame")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig("frame", width=e.width))
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        removed_widgets = []  # track for refresh

        for cls_name, wavs in review_data.items():
            # Class header
            cls_frame = tk.Frame(inner, bg=BG_CARD)
            cls_frame.pack(fill="x", padx=4, pady=4)

            hdr = tk.Frame(cls_frame, bg=BG_CARD)
            hdr.pack(fill="x", padx=8, pady=(6, 2))
            tk.Label(hdr, text=f"{cls_name.upper().replace('_', ' ')}  ({len(wavs)} clips)",
                     font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=FG_PRIMARY).pack(side="left")

            def approve_all(name=cls_name, wavlist=wavs, frame=cls_frame):
                dest = RAW_DIR / name
                dest.mkdir(parents=True, exist_ok=True)
                moved = 0
                for w in list(wavlist):
                    try:
                        shutil.move(str(w), str(dest / w.name))
                        moved += 1
                    except Exception:
                        pass
                frame.destroy()
                self._set_status(f"Approved {moved} clips for '{name}'", SUCCESS)

            def reject_all(wavlist=wavs, frame=cls_frame):
                for w in list(wavlist):
                    try:
                        w.unlink()
                    except Exception:
                        pass
                frame.destroy()

            tk.Button(hdr, text="✓ Approve All", font=("Segoe UI", 9, "bold"),
                      bg=SUCCESS, fg="white", relief="flat", cursor="hand2", padx=8, pady=2,
                      command=approve_all).pack(side="right", padx=2)
            tk.Button(hdr, text="✗ Reject All", font=("Segoe UI", 9),
                      bg=DANGER, fg="white", relief="flat", cursor="hand2", padx=8, pady=2,
                      command=reject_all).pack(side="right", padx=2)

            # Individual clips
            for wav in wavs:
                row = tk.Frame(cls_frame, bg=BG_CARD)
                row.pack(fill="x", padx=12, pady=1)

                fname = wav.stem
                tk.Label(row, text=f"  {fname}", font=("Consolas", 9),
                         bg=BG_CARD, fg=FG_SECONDARY).pack(side="left")

                def play_clip(w=wav):
                    def _play():
                        try:
                            import sounddevice as sd
                            import scipy.io.wavfile as wavfile
                            sr, data = wavfile.read(str(w))
                            sd.play(data, sr)
                        except Exception as e:
                            print(f"[Play] Error: {e}")
                    threading.Thread(target=_play, daemon=True).start()

                def approve_one(w=wav, name=cls_name, r=row):
                    dest = RAW_DIR / name
                    dest.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.move(str(w), str(dest / w.name))
                        r.destroy()
                    except Exception:
                        pass

                def reject_one(w=wav, r=row):
                    try:
                        w.unlink()
                        r.destroy()
                    except Exception:
                        pass

                tk.Button(row, text="✓", font=("Segoe UI", 9), bg=SUCCESS, fg="white",
                          relief="flat", width=2, cursor="hand2",
                          command=approve_one).pack(side="right", padx=1)
                tk.Button(row, text="✗", font=("Segoe UI", 9), bg=DANGER, fg="white",
                          relief="flat", width=2, cursor="hand2",
                          command=reject_one).pack(side="right", padx=1)
                tk.Button(row, text="🔊", font=("Segoe UI", 9), bg=ACCENT, fg="white",
                          relief="flat", width=2, cursor="hand2",
                          command=play_clip).pack(side="right", padx=1)

        # Bottom buttons
        bottom = tk.Frame(win, bg=BG_DARK)
        bottom.pack(fill="x", padx=12, pady=12)

        def approve_everything():
            for cls_name, wavs in review_data.items():
                dest = RAW_DIR / cls_name
                dest.mkdir(parents=True, exist_ok=True)
                for w in wavs:
                    try:
                        shutil.move(str(w), str(dest / w.name))
                    except Exception:
                        pass
            self._set_status(f"Approved all {total_clips} clips", SUCCESS)
            self._refresh_class_list()
            win.destroy()

        tk.Button(bottom, text=f"✓ Approve All {total_clips} Clips", font=("Segoe UI", 12, "bold"),
                  bg=SUCCESS, fg="white", relief="flat", cursor="hand2", padx=20, pady=8,
                  command=approve_everything).pack(side="left")

        tk.Button(bottom, text="Close", font=("Segoe UI", 11),
                  bg=BG_INPUT, fg=FG_PRIMARY, relief="flat", cursor="hand2", padx=16, pady=8,
                  command=lambda: (self._refresh_class_list(), win.destroy())).pack(side="right")

    def _on_train(self):
        if self._recording or self._listening:
            messagebox.showinfo("Busy", "Stop recording/listening first.")
            return

        # Validate clip counts
        classes = self.sounds.get("classes", {})
        min_clips = self.sounds.get("min_clips_to_train", 15)
        low = []
        for name in classes:
            c = count_clips(name)
            if c < min_clips:
                low.append(f"  {name}: {c}/{min_clips}")

        if low:
            msg = f"These classes have fewer than {min_clips} clips:\n" + "\n".join(low)
            msg += "\n\nTrain anyway? (accuracy may be poor)"
            if not messagebox.askyesno("Low Data Warning", msg):
                return

        # Show progress bar
        self._train_progress_var = tk.DoubleVar(value=0.0)
        self._train_pct_var = tk.StringVar(value="Preparing... 0%")

        self._progress_frame = tk.Frame(self._class_container, bg=BG_CARD)
        self._progress_frame.pack(fill="x", padx=8, pady=8)

        tk.Label(self._progress_frame, text="🧠 Training Model",
                 font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=FG_PRIMARY
                 ).pack(pady=(8, 2))

        self._train_pct_label = tk.Label(self._progress_frame, textvariable=self._train_pct_var,
                                          font=("Segoe UI", 10), bg=BG_CARD, fg=ACCENT)
        self._train_pct_label.pack()

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Train.Horizontal.TProgressbar",
                         background=ACCENT, troughcolor=BG_INPUT, thickness=18)

        self._progress_bar = ttk.Progressbar(self._progress_frame, orient="horizontal",
                                              length=400, mode="determinate",
                                              variable=self._train_progress_var,
                                              style="Train.Horizontal.TProgressbar")
        self._progress_bar.pack(padx=16, pady=(4, 4))

        self._train_stage_label = tk.Label(self._progress_frame, text="Loading TensorFlow...",
                                            font=("Segoe UI", 9), bg=BG_CARD, fg=FG_DIM)
        self._train_stage_label.pack(pady=(0, 8))

        self._set_status("🧠 Training model...", WARNING)
        self._btn_train.config(state="disabled", text="Training...")
        self._btn_listen.config(state="disabled")
        self._btn_add.config(state="disabled")

        def train_thread():
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(TRAINING_SCRIPT)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, encoding="utf-8", errors="replace",
                )

                for line in proc.stdout:
                    line = line.strip()
                    if line.startswith("PROGRESS:"):
                        # Parse: PROGRESS:epoch:3:total:25:stage:frozen:val_acc:0.8571
                        parts = line.split(":")
                        try:
                            epoch = int(parts[2])
                            total = int(parts[4])
                            stage = parts[6]
                            val_acc = float(parts[8])
                            pct = (epoch / total) * 100.0
                            stage_text = "Stage 1: Frozen backbone" if stage == "frozen" else "Stage 2: Fine-tuning"
                            self.root.after(0, lambda p=pct, s=stage_text, e=epoch, t=total, v=val_acc: (
                                self._train_progress_var.set(p),
                                self._train_pct_var.set(f"Epoch {e}/{t} — {p:.0f}%  |  Val acc: {v:.1%}"),
                                self._train_stage_label.config(text=s),
                            ))
                        except (IndexError, ValueError):
                            pass
                    elif "Auto-exporting TFLite" in line:
                        self.root.after(0, lambda: (
                            self._train_pct_var.set("Exporting TFLite... 95%"),
                            self._train_progress_var.set(95),
                            self._train_stage_label.config(text="Converting to lightweight model"),
                        ))

                proc.wait()

                if proc.returncode == 0:
                    self.sounds = load_sounds()
                    self.sounds["model_version"] = self.sounds.get("model_version", 0) + 1
                    save_sounds(self.sounds)
                    self.root.after(0, lambda: (
                        self._train_progress_var.set(100),
                        self._train_pct_var.set(f"✓ Complete! Model v{self.sounds['model_version']}"),
                        self._train_stage_label.config(text="Training finished successfully"),
                        self._set_status(f"✓ Training complete! Model v{self.sounds['model_version']}", SUCCESS),
                    ))
                else:
                    self.root.after(0, lambda: (
                        self._train_pct_var.set("Training failed"),
                        self._train_stage_label.config(text="Check terminal for errors"),
                        self._set_status("Training failed", DANGER),
                    ))
            except Exception as e:
                self.root.after(0, lambda: self._set_status(f"Training error: {e}", DANGER))
            finally:
                def cleanup():
                    self._btn_train.config(state="normal", text="🧠 Train Model")
                    self._btn_listen.config(state="normal")
                    self._btn_add.config(state="normal")
                    # Remove progress bar after 3 seconds
                    self.root.after(3000, lambda: (
                        self._progress_frame.destroy() if self._progress_frame.winfo_exists() else None,
                        self._refresh_class_list(),
                    ))
                self.root.after(0, cleanup)

        threading.Thread(target=train_thread, daemon=True).start()

    # ═══════════════════════════════════════════════════════════
    # LISTENING / DETECTION
    # ═══════════════════════════════════════════════════════════

    def _on_toggle_listen(self):
        if self._listening:
            self._stop_listening()
        else:
            self._start_listening()

    def _start_listening(self):
        if self._recording:
            messagebox.showinfo("Busy", "Stop recording first.")
            return
        if not MODEL_PATH.exists():
            messagebox.showwarning("No Model", "Train a model first before listening.")
            return

        self._listening = True
        self._btn_listen.config(text="⏹ Stop Listening", bg=DANGER)
        self._btn_train.config(state="disabled")
        self._btn_add.config(state="disabled")
        self._set_status("👂 Listening for sounds...", ACCENT)

        # Load class names
        if CLASS_NAMES_PATH.exists():
            class_names = CLASS_NAMES_PATH.read_text(encoding="utf-8").strip().split("\n")
        else:
            class_names = list(self.sounds["classes"].keys())

        from gatekeeper.pipeline import load_config_from_env_and_args, GatekeeperPipeline
        from inference.worker import InferenceWorker

        self._inference_q = queue.Queue(maxsize=32)

        def on_prediction(event):
            self._detection_events.put(event)

        # Patch sys.argv for gatekeeper
        sys.argv = [sys.argv[0], "--duration", "9999"]
        cfg, _ = load_config_from_env_and_args()

        self._inference_worker = InferenceWorker(
            tflite_path=MODEL_PATH,
            class_names=class_names,
            input_queue=self._inference_q,
            output_callback=on_prediction,
            auto_delete=True,
        )
        self._gk_pipeline = GatekeeperPipeline(cfg, inference_queue=self._inference_q)

        self._inference_worker.start()

        def gk_thread():
            try:
                self._gk_pipeline.run(duration_s=9999)
            except Exception:
                pass

        self._gk_thread = threading.Thread(target=gk_thread, daemon=True)
        self._gk_thread.start()

    def _stop_listening(self):
        self._listening = False
        self._btn_listen.config(text="▶ Start Listening", bg=ACCENT)
        self._btn_train.config(state="normal")
        self._btn_add.config(state="normal")
        self._set_status("Stopped listening.", FG_SECONDARY)

        if self._gk_pipeline:
            self._gk_pipeline.request_stop()

        if self._inference_worker:
            self._inference_worker.stop(timeout=3)

    def _poll_detection(self):
        """Poll detection queue and update display."""
        try:
            while True:
                event = self._detection_events.get_nowait()
                self._show_detection(event)
        except queue.Empty:
            pass
        self.root.after(150, self._poll_detection)

    def _show_detection(self, event):
        cls_name = event.predicted_class
        conf = event.confidence

        # Drop detection if confidence is 85% or below
        if conf <= 0.85:
            return

        # Get pattern info
        pid = self.sounds.get("classes", {}).get(cls_name, {}).get("pattern_id", "?")
        pat = self.catalog.get(str(pid), {})
        pat_name = pat.get("name", "Unknown")
        pat_color = pat.get("color", [100, 100, 100])
        pat_vib = pat.get("vibration", "off")
        pat_led = pat.get("led", "off")
        hex_color = f"#{pat_color[0]:02x}{pat_color[1]:02x}{pat_color[2]:02x}"

        # Update detection card
        self._det_class.config(text=cls_name.upper().replace("_", " "), fg=hex_color)
        self._det_confidence.config(text=f"Confidence: {conf:.1%}")
        self._det_pattern.config(text=f"Pattern #{pid}: {pat_name}")
        self._det_vibration.config(text=f"LED: {pat_led}  |  Vibration: {pat_vib}")

        self._det_color_box.config(bg=hex_color)
        self._det_color_label.config(text=f"  Color: RGB({pat_color[0]},{pat_color[1]},{pat_color[2]})  ",
                                      bg=hex_color,
                                      fg="white" if sum(pat_color) < 400 else "black")

        now_str = datetime.now().strftime("%H:%M:%S")
        self._det_time.config(text=f"Detected at {now_str}")
        self._det_latency.config(text=f"Inference: {event.inference_ms:.0f}ms  |  Clip: {event.clip_duration_s:.1f}s")

        # ── Send sound class ID to ESP32 via BLE ──
        ble_sent = False
        cls_id = self.sounds.get("classes", {}).get(cls_name, {}).get("id")
        if self._ble_connected and self._ble_bridge and cls_id is not None:
            try:
                ble_sent = self._ble_bridge.send_id(cls_id)
            except Exception as e:
                print(f"[BLE] Send failed: {e}")

        ble_tag = " 📡" if ble_sent else ""

        # Flash card background
        self._det_frame.config(bg=hex_color)
        self.root.after(600, lambda: self._det_frame.config(bg=BG_CARD))

        # Add to history
        entry = f"{now_str}  {cls_name:>12s}  {conf:.0%}  #{pid}{ble_tag}"
        self._history_list.insert(0, entry)
        if self._history_list.size() > 50:
            self._history_list.delete(50)

    # ═══════════════════════════════════════════════════════════
    # BLE CONNECTION
    # ═══════════════════════════════════════════════════════════

    def _on_toggle_ble(self):
        if self._ble_connected:
            self._ble_disconnect()
        else:
            self._ble_connect()

    def _ble_connect(self):
        self._set_status("📡 Scanning for ESP32...", WARNING)
        self._btn_ble.config(state="disabled", text="Scanning...")

        def connect_thread():
            try:
                from ble.bridge import BLEBridgeSync
                bridge = BLEBridgeSync(sounds_path=SOUNDS_JSON)
                ok = bridge.connect(timeout=12.0)
                if ok:
                    self._ble_bridge = bridge
                    self._ble_connected = True
                    self.root.after(0, lambda: (
                        self._ble_status.set("BLE: Connected ✓"),
                        self._ble_indicator.config(fg=SUCCESS),
                        self._btn_ble.config(state="normal", text="📡 Disconnect", bg=DANGER),
                        self._set_status("📡 ESP32 connected!", SUCCESS),
                    ))
                else:
                    self.root.after(0, lambda: (
                        self._ble_status.set("BLE: Not Found"),
                        self._ble_indicator.config(fg=DANGER),
                        self._btn_ble.config(state="normal", text="📡 Connect ESP32", bg="#6366f1"),
                        self._set_status("ESP32 not found. Is it powered on?", DANGER),
                    ))
            except Exception as e:
                self.root.after(0, lambda: (
                    self._btn_ble.config(state="normal", text="📡 Connect ESP32", bg="#6366f1"),
                    self._set_status(f"BLE error: {e}", DANGER),
                ))

        threading.Thread(target=connect_thread, daemon=True).start()

    def _ble_disconnect(self):
        if self._ble_bridge:
            try:
                self._ble_bridge.disconnect()
            except Exception:
                pass
        self._ble_bridge = None
        self._ble_connected = False
        self._ble_status.set("BLE: Disconnected")
        self._ble_indicator.config(fg=FG_DIM)
        self._btn_ble.config(text="📡 Connect ESP32", bg="#6366f1")
        self._set_status("ESP32 disconnected.", FG_SECONDARY)

    # ═══════════════════════════════════════════════════════════
    # RUN
    # ═══════════════════════════════════════════════════════════

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        """Clean shutdown: disconnect BLE and stop listening."""
        if self._listening:
            self._stop_listening()
        if self._ble_connected:
            self._ble_disconnect()
        self.root.destroy()


def main() -> int:
    app = SoundFeedbackApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
