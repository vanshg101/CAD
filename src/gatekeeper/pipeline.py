import argparse
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from scipy.io import wavfile


@dataclass
class GatekeeperConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_ms: int = 50
    trigger_multiplier: float = 2.4
    min_trigger_rms_delta: float = 0.0012
    trigger_consecutive_blocks: int = 3
    trigger_cooldown_seconds: float = 2.0
    baseline_window_seconds: int = 10
    ring_buffer_seconds: int = 1
    silence_seconds_to_stop: float = 1.0
    min_clip_seconds: float = 0.7
    max_clip_seconds: float = 8.0
    baseline_floor_rms: float = 1e-4
    baseline_warmup_seconds: float = 1.0
    silence_baseline_factor: float = 1.1
    default_mic_device: Optional[int] = None
    temp_dir: Path = Path("temp_triggers")


class GatekeeperPipeline:
    def __init__(self, config: GatekeeperConfig, inference_queue: "queue.Queue | None" = None):
        self.cfg = config
        self.inference_queue = inference_queue
        self.block_size = max(1, int(self.cfg.sample_rate * self.cfg.block_ms / 1000))
        self.block_duration_s = self.block_size / float(self.cfg.sample_rate)

        self.ring_buffer = deque(
            maxlen=max(1, int(self.cfg.ring_buffer_seconds / self.block_duration_s))
        )
        self.rms_history = deque(
            maxlen=max(1, int(self.cfg.baseline_window_seconds / self.block_duration_s))
        )

        self.state = "LISTENING"
        self.pre_trigger_chunks: list[np.ndarray] = []
        self.recorded_chunks: list[np.ndarray] = []
        self.current_recording_seconds = 0.0
        self.silence_seconds = 0.0
        self.trigger_baseline = 0.0
        self.trigger_rms = 0.0
        self.pending_trigger_blocks = 0
        self.last_trigger_end_time = 0.0

        self.save_queue: queue.Queue[tuple[np.ndarray, float, float]] = queue.Queue(maxsize=64)
        self.status_queue: queue.Queue[str] = queue.Queue()
        self.callback_errors: list[str] = []
        self.stop_event = threading.Event()
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)

        self.event_counter = 0
        self.trigger_count = 0
        self.saved_count = 0

    def request_stop(self) -> None:
        """Signal the pipeline to stop (thread-safe, can be called from any thread)."""
        self.stop_event.set()

    def _current_baseline(self) -> float:
        if not self.rms_history:
            return self.cfg.baseline_floor_rms
        baseline = float(np.mean(self.rms_history, dtype=np.float64))
        return max(baseline, self.cfg.baseline_floor_rms)

    def _writer_loop(self) -> None:
        self.cfg.temp_dir.mkdir(parents=True, exist_ok=True)
        while not self.stop_event.is_set() or not self.save_queue.empty():
            try:
                audio, baseline, trigger_rms = self.save_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            self.event_counter += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            file_name = f"trigger_{timestamp}_{self.event_counter:04d}.wav"
            file_path = self.cfg.temp_dir / file_name

            # Convert float32 [-1,1] to int16 for a compact WAV file.
            clipped = np.clip(audio, -1.0, 1.0)
            audio_int16 = (clipped * 32767.0).astype(np.int16)
            wavfile.write(str(file_path), self.cfg.sample_rate, audio_int16)

            duration_s = len(audio) / float(self.cfg.sample_rate)
            self.saved_count += 1
            self.status_queue.put(
                f"SAVED {file_path} | duration={duration_s:.2f}s baseline={baseline:.6f} trigger_rms={trigger_rms:.6f}"
            )

            # Push to inference pipeline if connected
            if self.inference_queue is not None:
                try:
                    self.inference_queue.put_nowait(str(file_path))
                except queue.Full:
                    self.status_queue.put("WARN inference_queue full; skipping inference for this clip")

            self.save_queue.task_done()

    def _start_recording(self, current_rms: float, baseline: float) -> None:
        self.state = "RECORDING"
        self.pre_trigger_chunks = [chunk.copy() for chunk in self.ring_buffer]
        self.recorded_chunks = []
        self.current_recording_seconds = 0.0
        self.silence_seconds = 0.0
        self.trigger_baseline = baseline
        self.trigger_rms = current_rms
        self.pending_trigger_blocks = 0
        self.trigger_count += 1
        self.status_queue.put(
            f"TRIGGER state=RECORDING baseline={baseline:.6f} current_rms={current_rms:.6f}"
        )

    def _finalize_recording(self) -> None:
        joined = self.pre_trigger_chunks + self.recorded_chunks
        if not joined:
            self.state = "LISTENING"
            return

        audio = np.concatenate(joined, axis=0)
        duration_s = len(audio) / float(self.cfg.sample_rate)

        if duration_s < self.cfg.min_clip_seconds:
            self.status_queue.put(
                f"SKIP clip too short ({duration_s:.2f}s < {self.cfg.min_clip_seconds:.2f}s)"
            )
        else:
            try:
                self.save_queue.put_nowait((audio, self.trigger_baseline, self.trigger_rms))
            except queue.Full:
                self.status_queue.put("DROP save_queue full; clip discarded to protect callback")

        self.state = "LISTENING"
        self.pre_trigger_chunks = []
        self.recorded_chunks = []
        self.current_recording_seconds = 0.0
        self.silence_seconds = 0.0
        self.last_trigger_end_time = time.monotonic()

    def _audio_callback(self, indata, frames, stream_time, status):
        del frames, stream_time
        if status:
            self.callback_errors.append(str(status))

        audio = indata[:, 0] if indata.ndim > 1 else indata
        chunk = np.array(audio, dtype=np.float32, copy=True)
        current_rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))
        baseline = self._current_baseline()

        self.ring_buffer.append(chunk)

        if self.state == "LISTENING":
            self.rms_history.append(current_rms)
            trigger_threshold = baseline * self.cfg.trigger_multiplier
            rms_delta = current_rms - baseline
            warmup_blocks = max(1, int(self.cfg.baseline_warmup_seconds / self.block_duration_s))
            in_cooldown = (
                time.monotonic() - self.last_trigger_end_time
            ) < self.cfg.trigger_cooldown_seconds

            is_over_threshold = (
                current_rms > trigger_threshold and rms_delta >= self.cfg.min_trigger_rms_delta
            )

            if len(self.rms_history) >= warmup_blocks and not in_cooldown and is_over_threshold:
                self.pending_trigger_blocks += 1
            else:
                self.pending_trigger_blocks = 0

            if self.pending_trigger_blocks >= self.cfg.trigger_consecutive_blocks:
                self._start_recording(current_rms=current_rms, baseline=baseline)
                return

        if self.state == "RECORDING":
            self.recorded_chunks.append(chunk)
            self.current_recording_seconds += self.block_duration_s

            silence_threshold = max(
                self.trigger_baseline * self.cfg.silence_baseline_factor,
                self.cfg.baseline_floor_rms * self.cfg.silence_baseline_factor,
            )
            if current_rms <= silence_threshold:
                self.silence_seconds += self.block_duration_s
            else:
                self.silence_seconds = 0.0

            reached_min = self.current_recording_seconds >= self.cfg.min_clip_seconds
            silence_stop = self.silence_seconds >= self.cfg.silence_seconds_to_stop
            reached_max = self.current_recording_seconds >= self.cfg.max_clip_seconds

            if reached_max or (reached_min and silence_stop):
                self._finalize_recording()

    def run(self, duration_s: int) -> int:
        self.writer_thread.start()
        self.cfg.temp_dir.mkdir(parents=True, exist_ok=True)

        print(
            "Starting gatekeeper | "
            f"duration={duration_s}s sr={self.cfg.sample_rate}Hz block={self.cfg.block_ms}ms "
            f"ring={self.cfg.ring_buffer_seconds}s baseline_window={self.cfg.baseline_window_seconds}s"
        )

        stream_kwargs = {
            "samplerate": self.cfg.sample_rate,
            "channels": self.cfg.channels,
            "blocksize": self.block_size,
            "dtype": "float32",
            "callback": self._audio_callback,
        }
        if self.cfg.default_mic_device is not None:
            stream_kwargs["device"] = self.cfg.default_mic_device

        start = time.time()
        with sd.InputStream(**stream_kwargs):
            while time.time() - start < duration_s:
                while True:
                    try:
                        print(self.status_queue.get_nowait())
                    except queue.Empty:
                        break
                time.sleep(0.05)

        # Final flush if recording is still active at shutdown.
        if self.state == "RECORDING":
            self._finalize_recording()

        self.save_queue.join()
        self.stop_event.set()
        self.writer_thread.join(timeout=2.0)

        while True:
            try:
                print(self.status_queue.get_nowait())
            except queue.Empty:
                break

        if self.callback_errors:
            print("Stream callback statuses:")
            for err in self.callback_errors:
                print(f"- {err}")

        print("Gatekeeper stopped cleanly")
        print(
            f"Summary | triggers={self.trigger_count} saved={self.saved_count} "
            f"temp_dir={self.cfg.temp_dir}"
        )
        return 0


def _parse_optional_int(value: str) -> Optional[int]:
    text = value.strip()
    if not text:
        return None
    return int(text)


def load_config_from_env_and_args() -> tuple[GatekeeperConfig, int]:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Phase 1 Gatekeeper audio trigger pipeline")
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--sample-rate", type=int, default=int(os.environ.get("SAMPLE_RATE", "16000")))
    parser.add_argument("--channels", type=int, default=int(os.environ.get("CHANNELS", "1")))
    parser.add_argument("--block-ms", type=int, default=int(os.environ.get("BLOCK_MS", "50")))
    parser.add_argument(
        "--trigger-multiplier",
        type=float,
        default=float(os.environ.get("TRIGGER_MULTIPLIER", "2.4")),
    )
    parser.add_argument(
        "--min-trigger-rms-delta",
        type=float,
        default=float(os.environ.get("MIN_TRIGGER_RMS_DELTA", "0.0012")),
    )
    parser.add_argument(
        "--trigger-consecutive-blocks",
        type=int,
        default=int(os.environ.get("TRIGGER_CONSECUTIVE_BLOCKS", "3")),
    )
    parser.add_argument(
        "--trigger-cooldown-seconds",
        type=float,
        default=float(os.environ.get("TRIGGER_COOLDOWN_SECONDS", "2.0")),
    )
    parser.add_argument(
        "--baseline-window-seconds",
        type=int,
        default=int(os.environ.get("BASELINE_WINDOW_SECONDS", "10")),
    )
    parser.add_argument(
        "--ring-buffer-seconds",
        type=int,
        default=int(os.environ.get("RING_BUFFER_SECONDS", "1")),
    )
    parser.add_argument(
        "--silence-seconds-to-stop",
        type=float,
        default=float(os.environ.get("SILENCE_SECONDS_TO_STOP", "1.0")),
    )
    parser.add_argument(
        "--min-clip-seconds",
        type=float,
        default=float(os.environ.get("MIN_CLIP_SECONDS", "0.7")),
    )
    parser.add_argument(
        "--max-clip-seconds",
        type=float,
        default=float(os.environ.get("MAX_CLIP_SECONDS", "8.0")),
    )
    parser.add_argument(
        "--baseline-warmup-seconds",
        type=float,
        default=float(os.environ.get("BASELINE_WARMUP_SECONDS", "1.0")),
    )
    parser.add_argument(
        "--silence-baseline-factor",
        type=float,
        default=float(os.environ.get("SILENCE_BASELINE_FACTOR", "1.1")),
    )
    parser.add_argument(
        "--default-mic-device",
        type=str,
        default=os.environ.get("DEFAULT_MIC_DEVICE", "").strip(),
    )
    parser.add_argument("--temp-dir", type=str, default="temp_triggers")

    args = parser.parse_args()

    config = GatekeeperConfig(
        sample_rate=args.sample_rate,
        channels=args.channels,
        block_ms=args.block_ms,
        trigger_multiplier=args.trigger_multiplier,
        min_trigger_rms_delta=args.min_trigger_rms_delta,
        trigger_consecutive_blocks=max(1, args.trigger_consecutive_blocks),
        trigger_cooldown_seconds=max(0.0, args.trigger_cooldown_seconds),
        baseline_window_seconds=args.baseline_window_seconds,
        ring_buffer_seconds=args.ring_buffer_seconds,
        silence_seconds_to_stop=args.silence_seconds_to_stop,
        min_clip_seconds=args.min_clip_seconds,
        max_clip_seconds=args.max_clip_seconds,
        baseline_warmup_seconds=args.baseline_warmup_seconds,
        silence_baseline_factor=args.silence_baseline_factor,
        default_mic_device=_parse_optional_int(args.default_mic_device),
        temp_dir=Path(args.temp_dir),
    )
    return config, args.duration


def main() -> int:
    cfg, duration_s = load_config_from_env_and_args()
    app = GatekeeperPipeline(cfg)
    return app.run(duration_s=duration_s)


if __name__ == "__main__":
    raise SystemExit(main())
