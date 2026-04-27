import argparse
import queue
import time

import numpy as np
import sounddevice as sd


def run(duration_s: int = 30, sample_rate: int = 16000, channels: int = 1, block_ms: int = 50) -> int:
    block_size = max(1, int(sample_rate * block_ms / 1000))
    rms_queue: queue.Queue[float] = queue.Queue()
    callback_errors = []

    def audio_callback(indata, frames, stream_time, status):
        del frames, stream_time
        if status:
            callback_errors.append(str(status))
        audio = indata[:, 0] if indata.ndim > 1 else indata
        rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
        rms_queue.put(rms)

    print(
        f"Starting mic smoke test for {duration_s}s | sample_rate={sample_rate}, "
        f"channels={channels}, block_ms={block_ms}"
    )

    start = time.time()
    processed = 0

    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        blocksize=block_size,
        dtype="float32",
        callback=audio_callback,
    ):
        while time.time() - start < duration_s:
            try:
                rms = rms_queue.get(timeout=0.25)
                processed += 1
                if processed % 20 == 0:
                    print(f"chunk={processed} rms={rms:.6f}")
            except queue.Empty:
                continue

    elapsed = time.time() - start
    print(f"Completed in {elapsed:.2f}s with {processed} chunks processed")

    if callback_errors:
        print("Stream callback reported statuses:")
        for err in callback_errors:
            print(f"- {err}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run microphone smoke test")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--block-ms", type=int, default=50)
    args = parser.parse_args()

    return run(
        duration_s=args.duration,
        sample_rate=args.sample_rate,
        channels=args.channels,
        block_ms=args.block_ms,
    )


if __name__ == "__main__":
    raise SystemExit(main())
