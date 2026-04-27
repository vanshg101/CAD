# 🔊 Intelligent Sound-to-Feedback System

A real-time ambient sound classification system that detects critical acoustic events (sirens, doorbells, alarms, etc.) and delivers instant haptic + visual feedback via an ESP32-S3 wearable band — designed as an accessibility aid for deaf and hard-of-hearing users.

---

## How It Works

```
Microphone → Gatekeeper → Mel-Spectrogram → CNN Classifier → BLE → ESP32 Haptic Band
            (trigger)     (feature extract)   (MobileNetV2)        (LED + vibration)
```

1. **Gatekeeper** continuously monitors the microphone, maintaining a rolling baseline of ambient noise. When a significant acoustic anomaly is detected, it captures a clip (with 1 s pre-roll).
2. **Brain** converts the audio clip into a mel-spectrogram image.
3. **Inference Worker** feeds the spectrogram to a lightweight TFLite CNN (MobileNetV2 transfer learning) and outputs a class prediction with confidence.
4. **Feedback Engine** maps the prediction to a user-configured LED + vibration pattern and sends a 1-byte command over BLE to the ESP32-S3 wearable band.

### Performance
| Metric | Target | Achieved |
|---|---|---|
| End-to-end latency | < 1.5 s | ~31 ms inference |
| CPU usage | < 25% | ✓ |
| Test accuracy | > 80% | 93.75% |

---

## Project Structure

```
├── scripts/
│   ├── app.py                  # Full GUI management app (tkinter)
│   ├── manage_sounds.py        # CLI: add/remove/list/retrain classes
│   ├── run_pipeline.py         # Full pipeline (--ble flag for ESP32)
│   ├── run_training.py         # 2-stage training + auto TFLite export
│   ├── export_tflite.py        # .keras → .tflite converter
│   ├── run_gatekeeper.py       # Standalone audio trigger capture
│   ├── run_inference_test.py   # Console-based inference test
│   ├── collect_training_data.py
│   └── audit_dataset.py
├── src/
│   ├── gatekeeper/pipeline.py  # Audio capture + dynamic trigger detection
│   ├── brain/
│   │   ├── spectrogram.py      # WAV → mel-spectrogram (224×224×3)
│   │   ├── dataset.py          # Dynamic dataset builder
│   │   └── augment.py          # SpecAugment, time-stretch, pitch-shift
│   ├── inference/worker.py     # TFLite consumer + hot-reload
│   ├── feedback/
│   │   ├── display.py          # Tkinter detection overlay window
│   │   ├── mapper.py           # Class → feedback pattern mapping
│   │   └── logger.py           # JSONL event logger
│   └── ble/bridge.py           # BLE Central (bleak) — 1-byte protocol
├── esp32/
│   ├── esp32_patterns.ino      # ESP32-S3 firmware (BLE GATT + 50 patterns)
│   └── sound_receiver/
│       └── sound_receiver.ino  # BLE receiver firmware
├── data/
│   ├── raw_triggers/{class}/   # Training WAV clips (gitignored)
│   ├── spectrograms/{class}/   # Cached spectrograms (gitignored)
│   └── models/                 # Trained models (gitignored)
│       └── class_names.txt     # Active class labels (tracked)
├── sounds.json                 # Class registry + pattern_id mapping
├── patterns_catalog.json       # 50 LED + vibration pattern definitions
├── config.json                 # Legacy feedback configuration
├── requirements.txt            # Runtime dependencies (Python 3.11+)
├── requirements-train-py311.txt # Training dependencies (TensorFlow)
├── .env.example                # Runtime configuration template
└── WORKFLOW.md                 # Development workflow & phase documentation
```

---

## Quick Start

### Prerequisites
- Python 3.11+ (TensorFlow requires ≤ 3.12)
- A working microphone
- *(Optional)* ESP32-S3 with the firmware flashed

### 1. Clone & Setup
```bash
git clone https://github.com/<your-username>/intelligent-sound-feedback.git
cd intelligent-sound-feedback

# Create virtual environment
python -m venv .venv311
.venv311\Scripts\activate        # Windows
# source .venv311/bin/activate   # macOS/Linux

# Install runtime deps
pip install -r requirements.txt

# Install training deps (if you plan to retrain the model)
pip install -r requirements-train-py311.txt
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env to tune trigger sensitivity, mic device, etc.
```

### 3. Run the GUI App
```bash
python scripts/app.py
```
From the GUI you can:
- Add/remove sound classes
- Record training clips
- Train the model (with live progress)
- Start real-time listening with detection display
- Browse and assign haptic patterns
- Connect to ESP32 via BLE

### 4. Run the CLI Pipeline
```bash
# Without ESP32
python scripts/run_pipeline.py --duration 120

# With ESP32 BLE
python scripts/run_pipeline.py --duration 120 --ble
```

### 5. Manage Sound Classes (CLI)
```bash
python scripts/manage_sounds.py list
python scripts/manage_sounds.py add --name car_horn
python scripts/manage_sounds.py set-pattern --name siren --pattern 3
python scripts/manage_sounds.py patterns
python scripts/manage_sounds.py retrain
```

---

## Training Your Own Model

1. Record at least 15 clips per class using the GUI or CLI gatekeeper.
2. Click **Train Model** in the GUI, or run:
   ```bash
   python scripts/run_training.py
   ```
3. Training uses a 2-stage approach:
   - **Stage 1**: Frozen MobileNetV2 backbone (lr=1e-3)
   - **Stage 2**: Fine-tune top 30 layers (lr=1e-5)
4. The trained `.tflite` model is auto-exported to `data/models/`.

---

## ESP32 Firmware

Flash either Arduino sketch to your ESP32-S3:

| File | Purpose |
|---|---|
| `esp32/esp32_patterns.ino` | Full 50-pattern LED + haptic driver |
| `esp32/sound_receiver/sound_receiver.ino` | BLE GATT receiver |

The protocol is simple: the laptop sends a **1-byte pattern ID** over BLE UART, and the ESP32 executes the corresponding LED + vibration pattern from its local lookup table.

---

## Pattern Catalog

50 pre-defined patterns combining:
- **10 colors**: Red, Orange, Amber, Green, Blue, Purple, Cyan, Pink, White, Rainbow
- **8 LED effects**: solid, pulse, strobe, double/triple flash, breathing, wave, SOS
- **9 vibration effects**: off, gentle, strong, double/triple tap, rapid buzz, long hold, heartbeat, escalate

Browse patterns in the GUI or view `patterns_catalog.json`.

---

## Hardware (ESP32 Wearable Band)

| Component | Model |
|---|---|
| MCU | ESP32-S3 Mini |
| Haptic Driver | DRV2605L |
| Vibration Motor | LRA 210Hz 1.5G |
| LEDs | WS2812B-2020 RGB |
| Battery | 3.7V 1000mAh LiPo |
| Charger | TP4056 USB-C |
| Level Shifter | SN74HCT125N |

---

## License

[MIT](LICENSE)
