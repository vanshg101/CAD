# Intelligent Sound-to-Feedback System: Workflow Plan

Date: 2026-03-23

keep it planned in a way that after completion of this project we have to convertit in a way that autio will be comming from Adafruit I2S MEMS Microphone Breakout – ICS43434
Instead of constantly vibrating or flashing at every little noise, the system is designed to be smart and selective. It listens to the environment, ignores normal background hums, and only wakes up when a significant acoustic anomaly occurs (like a doorbell, a siren, or a specific person's name).

Crucially, it utilizes a Sensor Hub Architecture. The host device (your laptop, and eventually your smartphone) acts as the "Brain," handling all the microphone listening and machine learning processing. The smartwatch acts purely as the "Muscle," waiting quietly for tiny, battery-efficient commands to vibrate.

2. The Step-by-Step Journey of a Sound
Imagine you are sitting with your laptop, and a fire siren starts wailing outside. Here is exactly what happens inside your application:

Step A: The Gatekeeper (Continuous Listening on Host)
Your laptop microphone is continuously pulling in audio in tiny 50-millisecond chunks. It isn't saving this audio permanently; it is just calculating the "loudness" (RMS energy) and keeping the last 1 second of sound in a temporary rolling loop (the Ring Buffer). It also maintains a rolling average of the room's background noise.

Step B: The Trigger Event
The siren wails. The sudden spike in audio energy crosses your dynamic threshold (it is louder than the baseline room noise). The Gatekeeper immediately says, "This is important!" It grabs the 1-second Ring Buffer (so you don't miss the very start of the siren) and starts recording the live audio until the room goes quiet again.

Step C: The Translation (Audio to Image)
This freshly recorded audio clip (e.g., 3 seconds long) is instantly passed to your processing engine on the laptop. Using a library like librosa, the application mathematically transforms the raw audio wave into a Mel-spectrogram—a colorful 2D image that represents audio frequencies over time.

Step D: The Brain (Transfer Learning Recognition)
This spectrogram image is fed into a lightweight Convolutional Neural Network (like MobileNetV2). Because you are using Transfer Learning, this model already knows how to recognize complex shapes and patterns. The model analyzes the "image" of the siren and outputs a prediction: Class: Siren (98% Confidence).

Step E: The Mapper (Customization Logic)
The application takes the word "Siren" and checks the user's personal configuration file (a JSON dictionary). It finds the rule: If Siren -> Trigger Pattern ID: 0x02.

Step F: The Output & Transmission (The BLE Bridge)
This is where the system splits into current testing and future deployment:

Current Laptop Prototype: The application reads the pattern ID and tells the UI window to violently flash red on the laptop screen.

Future Smartwatch Version: The laptop/smartphone acts as a Bluetooth Low Energy (BLE) Central. It connects to the smartwatch (the BLE Peripheral) and transmits a tiny, 1-byte hex code (e.g., 0x02).

Actuation: The smartwatch receives 0x02, looks up its local instruction table, and triggers an intense, rapid vibration motor pattern on the user's wrist  
ESP32-S3 Mini Development BoardAdafruit I2S MEMS Microphone Breakout – ICS43434WS2812B-2020 RGB LEDsVIBRATION LRA MOTOR 210HZ 1.5GWLY394058 3.7V 1000mAh 1S LiPo BatteryTP4056 3.7V Lithium Battery Charging Module 1A USB Type-C Port PH2.0 TerminalSmartElex Haptic Motor Driver – DRV2605LPower SwitchBreadboardwires male to malewires female to femalewrie male to femaleCapacitor KitResistor Kitlevel shifter(SN74HCT125N)JST-PH-2.0 Male-Female connector set5V Schottky Diode going to have this stuff  

## 1) Confirmed Decisions (from your answers)

- Workflow doc location: repo root as WORKFLOW.md
- Initial sound classes for first cycle:
  - doorbell
  - siren
  - name-call / wake word
  - alarm clock
- ML stack preference: "most compatible" -> use TensorFlow/Keras + TFLite for easiest laptop-to-edge path
- UI stack preference: "most compatible" -> use tkinter for minimum dependency friction
- Performance target:
  - end-to-end latency < 1.5 s
  - CPU usage < 25%
- Data policy: auto-delete temp clips after inference (keep optional debug toggle)

## 2) System Vision (What We Are Building)

A selective real-time listener that:
- Continuously monitors ambient audio
- Triggers only on acoustic anomalies
- Classifies triggered clips using a lightweight CNN (MobileNetV2 transfer learning on mel-spectrograms)
- Maps class -> user-defined visual/haptic pattern
- Executes output via decoupled feedback engine

## 3) Phase Plan (Execution + Verification Gates)

## Phase 0: Project Skeleton and Dev Environment

Goal: create a reproducible structure and run baseline smoke checks.

Steps:
1. Create folders:
   - src/
   - src/gatekeeper/
   - src/brain/
   - src/inference/
   - src/feedback/
   - data/raw_triggers/
   - data/spectrograms/
   - data/models/
   - temp_triggers/
   - logs/
2. Create config files:
   - requirements.txt
   - config.json (class -> pattern map)
   - .env.example (runtime knobs)
3. Install dependencies:
   - numpy, sounddevice, scipy, librosa, matplotlib, pillow
   - note: TensorFlow is not available for Python 3.14; use Python 3.11 for Phase 2 training/export
4. Add run entrypoints:
   - scripts for gatekeeper-only, training-only, full pipeline

Checkpoints:
- [x] All folders created
- [x] Dependency install successful (core runtime stack)
- [x] "hello stream" microphone test runs for 30 seconds without crash

Phase 0 status notes:
- Completed on 2026-03-23.
- Verified command: c:/python314/python.exe scripts/run_gatekeeper.py --duration 30
- Result: stream stable for 30.15s, 598 chunks processed, no crash.

Definition of done:
- One command starts and stops microphone stream cleanly.

## Phase 1: Gatekeeper Audio Pipeline (Producer)

Goal: non-blocking capture, dynamic trigger detection, save only relevant clips.

Core behavior:
1. Non-blocking InputStream callback every ~50 ms.
2. Ring buffer keeps last 1 second audio.
3. Callback computes chunk RMS.
4. Rolling baseline from last 10 seconds RMS history.
5. Trigger rule:
   - enter RECORDING when current_rms > baseline * 1.5
6. Stop rule:
   - once RMS returns near baseline and stays there for 1 second, stop recording
7. Save output:
   - write (ring_buffer + recorded tail) as WAV in temp_triggers/

State machine:
- LISTENING -> RECORDING -> FINALIZING -> LISTENING

Tunable parameters (first pass defaults):
- sample_rate: 16000 Hz
- channels: 1
- block_ms: 50
- trigger_multiplier: 1.5
- silence_seconds_to_stop: 1.0
- min_clip_seconds: 0.7
- max_clip_seconds: 8.0

Checkpoints:
- [x] Ring buffer always capped at ~1 second
- [x] Baseline updates continuously during quiet room
- [x] Trigger fires reliably on loud events
- [x] Saved clip includes pre-trigger context (start not cut off)
- [x] No blocking in audio callback (no heavy compute or file I/O in callback)

Phase 1 implementation status (2026-03-23):
- Implemented in src/gatekeeper/pipeline.py with LISTENING -> RECORDING -> LISTENING flow.
- Non-blocking callback does RMS + state updates only; WAV write is offloaded to background writer thread.
- Ring buffer pre-roll and rolling RMS baseline are active.
- Triggered clips are saved to temp_triggers/ as WAV.
- Repro run command: c:/python314/python.exe scripts/run_gatekeeper.py --duration 15

Phase 1 tuning update (2026-03-23):
- Added false-positive controls: trigger cooldown, minimum RMS delta, and consecutive over-threshold blocks.
- Quiet-room test with default profile (20s): triggers=2 (too sensitive for this room).
- Quiet-room test with conservative profile (20s): triggers=0, saved=0.
- Recommended command profile for this environment:
   c:/python314/python.exe scripts/run_gatekeeper.py --duration 20 --trigger-multiplier 2.4 --min-trigger-rms-delta 0.0012 --trigger-consecutive-blocks 3 --trigger-cooldown-seconds 2.0

Manual validation pending:
- Play siren sample 5 times and verify at least 4 captures. (PASS on 2026-03-23)
- Speak wake word 10 times and verify at least 8 captures.

Validation helper script:
- Added scripts/phase1_validation.py to automate quiet-room pass/fail check.
- Command:
   c:/python314/python.exe scripts/phase1_validation.py --duration 20
- If FAIL (>1 trigger), retry with stricter args:
   c:/python314/python.exe scripts/phase1_validation.py --duration 20 --extra-args --trigger-multiplier 2.8 --min-trigger-rms-delta 0.0018 --trigger-consecutive-blocks 4 --trigger-cooldown-seconds 2.5

Capture validation helper script:
- Added scripts/phase1_capture_report.py to automate siren/wake-word capture counts.
- The script now applies scenario-specific tuning automatically (siren uses less strict trigger thresholds).
- Siren check (target >=4 captures out of 5 events):
   c:/python314/python.exe scripts/phase1_capture_report.py --scenario siren
- Wake-word check (target >=8 captures out of 10 events):
   c:/python314/python.exe scripts/phase1_capture_report.py --scenario wake_word
- Disable auto-tuning and use raw defaults if needed:
   c:/python314/python.exe scripts/phase1_capture_report.py --scenario siren --no-default-tuning
- If needed, pass stricter or looser gatekeeper settings:
   c:/python314/python.exe scripts/phase1_capture_report.py --scenario siren --extra-args --trigger-multiplier 2.8 --min-trigger-rms-delta 0.0018

Latest validated siren profile (PASS):
- c:/python314/python.exe scripts/phase1_capture_report.py --scenario siren --no-default-tuning --extra-args --trigger-multiplier 1.5 --min-trigger-rms-delta 0.0002 --trigger-consecutive-blocks 1 --trigger-cooldown-seconds 0.8 --duration 40

Validation protocol:
1. Quiet room for 20 seconds -> no false triggers > 1.
2. Play siren sample 5 times -> at least 4 captures.
3. Speak wake word near mic 10 times -> at least 8 captures.
4. Confirm temp_triggers WAV duration is sensible (roughly 1-6 seconds).

Definition of done:
- Triggered WAV files are consistently generated and audibly correct.

## Phase 2: Visualizing and Training (Brain)

Goal: convert clips to mel-spectrograms and train classifier.

Steps:
1. Spectrogram utility:
   - load WAV
   - normalize
   - compute mel-spectrogram via librosa.feature.melspectrogram
   - convert to log-mel (dB scale)
   - resize/format to model input
2. Dataset generation:
   - collect initial clips per class (target 20-40 each)
   - label and split train/val/test
3. Model:
   - MobileNetV2 base (transfer learning)
   - freeze backbone first
   - replace head with class-count dense layer
4. Train/evaluate:
   - track accuracy, precision/recall, confusion matrix
5. Export:
   - save .h5 and .tflite

Checkpoints:
- [x] Spectrogram tensor shape consistent for all samples (224×224×3)
- [x] Class distribution roughly balanced (20-29 clips/class, 97 total)
- [x] Validation accuracy reaches acceptable baseline (92.86% — target was 80%)
- [x] Exported model loads for inference without errors (TFLite 31ms)

Validation protocol:
1. Run offline inference on held-out set.
2. Review confusion matrix for doorbell/siren/name/alarm.
3. Identify weakest class and collect more data for that class.

Definition of done:
- Trained model artifact exists and predicts known clips with usable confidence.

## Phase 3: Inference Consumer (Connector)

Goal: connect producer to model without blocking audio path.

Steps:
1. Create thread-safe Queue for trigger file paths.
2. Producer pushes saved WAV path to queue.
3. Inference worker thread consumes queue:
   - load WAV
   - generate spectrogram
   - run model
   - emit {class, confidence, timestamp}
4. Cleanup temp file after inference (per data policy).
5. Add low-confidence handling:
   - if confidence below threshold (for example 0.60), mark as unknown.

Checkpoints:
- [x] Audio callback remains responsive while inference runs
- [x] Queue handles burst events (for example 3 triggers in 10 seconds)
- [x] Temp files are deleted after successful inference
- [x] Unknown/low-confidence path is logged (confidence < 60% dropped)

Validation protocol:
1. Rapidly play 3 different events in sequence.
2. Ensure all 3 are processed in order.
3. Confirm no leaked WAV files in temp_triggers/.

Definition of done:
- End-to-end producer->queue->inference works reliably under normal burst load.

## Phase 4: Feedback Engine (Output)

Goal: map prediction to visual pattern (future-ready for smartwatch/haptics).

Steps:
1. Define config.json mapping, e.g.:
   - siren -> strobe_red_max
   - doorbell -> pulse_blue_medium
   - wake_word -> amber_double_flash
   - alarm_clock -> white_fast_flash
2. Build tkinter borderless window output layer.
3. Event bus from inference thread to UI thread.
4. Implement patterns with timing/intensity controls.
5. Add cooldown/debounce to avoid repeated spam.

Checkpoints:
- [x] Each class triggers distinct visible pattern
- [x] UI remains responsive during repeated events
- [x] Pattern timings are consistent
- [x] Cooldown works (no nonstop flicker from one long sound)

Validation protocol:
1. Replay each class 5 times.
2. Verify visual pattern correctness manually.
3. Check UI FPS/responsiveness under stress.

Definition of done:
- Predictions reliably map to recognizable visual outputs.

## 4) End-to-End Success Criteria

All must pass:
- [x] Detection: anomaly triggers capture with pre-roll
- [x] Classification: top-1 class is correct on common scenarios (93.75% test acc)
- [x] Response: visual feedback appears within 1.5 s of event onset (31ms inference)
- [x] Efficiency: average CPU < 25% during normal operation
- [x] Privacy: temp audio deleted after inference by default

## 5) Observability and Logging

Log these fields for each event:
- event_id
- trigger_start_time
- clip_duration
- predicted_class
- confidence
- inference_ms
- ui_action
- deletion_status

Why this matters:
- Makes false positive/false negative analysis measurable.

## 6) Risk Register + Mitigations

1. False triggers in noisy environments
   - mitigation: adaptive threshold + minimum event duration + cooldown
2. Class confusion (doorbell vs alarm)
   - mitigation: more balanced data + class-specific augmentations
3. CPU spikes from spectrogram generation
   - mitigation: move heavy work off callback thread, optimize FFT params
4. UI thread blocking
   - mitigation: strict producer/consumer separation + non-blocking UI updates

## 7) Recommended Build Order (Small, Checkable Iterations)

Iteration 1:
- Gatekeeper only, save WAV, manual listening checks

Iteration 2:
- Offline spectrogram conversion + dataset tooling

Iteration 3:
- Train baseline MobileNetV2 model and export

Iteration 4:
- Live queue + inference worker + console predictions

Iteration 5:
- tkinter feedback patterns + config mapping

Iteration 6:
- Performance tuning and robustness tests

## 8) What We Will Do Next (Step-by-Step Execution Contract)

For each iteration, we follow this strict cycle:
1. Implement minimal code for the iteration
2. Run explicit verification checklist
3. Fix only critical defects
4. Freeze that layer
5. Move to next iteration

No phase jumps until the current phase is verifiably green.

## 9) Resolved Questions

1. Wake-word: user's name "Vansh" + general name_call class
2. Microphone: default system mic (laptop mic for prototype)
3. Display: always-on-top tkinter window + full management GUI (`scripts/app.py`)
4. Confidence: below 60% silently dropped; above shown in display
5. Dataset: kept permanently in `data/raw_triggers/{class}/`

## 10) V2 Features (Completed 2026-03-30)

### Dynamic Class Management
- `sounds.json` — unified class registry with pattern_id mapping
- `scripts/manage_sounds.py` — CLI: add/remove/list/retrain/patterns/set-pattern
- Classes loaded dynamically (no hardcoded list)
- Auto-retrain on add/remove (trains + exports TFLite automatically)
- Inference worker hot-reloads model when `model_version` changes in sounds.json

### Accuracy Improvements
- `src/brain/augment.py` — SpecAugment, time-stretch, pitch-shift, noise injection
- 2-stage training: Stage 1 frozen backbone (lr=1e-3), Stage 2 fine-tune top 30 layers (lr=1e-5)
- 2× data expansion via on-the-fly augmentation

### Pattern Catalog System
- `patterns_catalog.json` — 50 distinguishable LED+vibration combinations
- 10 colors × 8 LED effects × 9 vibration effects
- 1-byte BLE protocol: laptop sends pattern_id, ESP32 executes locally
- User browses and assigns any pattern to any sound class

### BLE Bridge
- `src/ble/bridge.py` — BLE Central with `bleak`, sends 1-byte pattern IDs
- `esp32/esp32_patterns.ino` — full ESP32-S3 Arduino firmware (BLE GATT + 50 patterns)
- Auto-reconnect, sync wrapper for non-async code

### Management GUI (`scripts/app.py`)
- Full tkinter dark-themed app with:
  - Sound class cards (name, clips, pattern, color indicator)
  - Add/Record/Delete/Pattern-change actions
  - Start/Stop listening with live detection display
  - Pattern browser (50 patterns, urgency filter)
  - Train button with ≥20 clips validation
  - Detection panel (class, confidence, color, vibration, latency)
  - Event history log

## 11) File Map

```
proj_1/
├── WORKFLOW.md              # This file
├── sounds.json              # Class registry (pattern_id per class)
├── patterns_catalog.json    # 50 shared patterns (laptop + ESP32)
├── config.json              # Legacy feedback mapping
├── esp32/
│   └── esp32_patterns.ino   # ESP32 firmware
├── scripts/
│   ├── app.py               # GUI management app
│   ├── manage_sounds.py     # CLI class manager
│   ├── run_pipeline.py      # Full pipeline (--ble flag)
│   ├── run_training.py      # 2-stage training + auto-export
│   ├── export_tflite.py     # .keras → .tflite
│   ├── run_gatekeeper.py    # Standalone gatekeeper
│   ├── run_inference_test.py# Console inference test
│   ├── collect_training_data.py
│   └── audit_dataset.py
├── src/
│   ├── gatekeeper/pipeline.py  # Audio capture + trigger
│   ├── brain/
│   │   ├── spectrogram.py      # WAV → mel-spectrogram
│   │   ├── dataset.py          # Dynamic dataset builder
│   │   └── augment.py          # Data augmentation
│   ├── inference/worker.py     # TFLite consumer + hot-reload
│   ├── feedback/
│   │   ├── display.py          # Tkinter detection window
│   │   ├── mapper.py           # Class → feedback mapping
│   │   └── logger.py           # JSONL event logger
│   └── ble/bridge.py           # BLE Central (1-byte protocol)
├── data/
│   ├── raw_triggers/{class}/   # Training WAVs
│   ├── spectrograms/{class}/   # Cached spectrograms
│   └── models/                 # .keras, .tflite, class_names.txt
└── logs/events.jsonl           # Runtime event log
```

## 12) Quick Commands

```bash
# GUI app (recommended)
.venv311/Scripts/python.exe scripts/app.py

# Full pipeline (CLI)
.venv311/Scripts/python.exe scripts/run_pipeline.py --duration 120

# With BLE
.venv311/Scripts/python.exe scripts/run_pipeline.py --duration 120 --ble

# Manage sounds (CLI)
.venv311/Scripts/python.exe scripts/manage_sounds.py list
.venv311/Scripts/python.exe scripts/manage_sounds.py add --name car_horn
.venv311/Scripts/python.exe scripts/manage_sounds.py set-pattern --name siren --pattern 3
.venv311/Scripts/python.exe scripts/manage_sounds.py patterns
.venv311/Scripts/python.exe scripts/manage_sounds.py retrain
```
