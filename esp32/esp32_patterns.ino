/*
 * ESP32-S3 Sound Feedback Actuator
 * 
 * BLE Peripheral (Nordic UART Service) that receives pattern IDs
 * from the laptop and executes LED + vibration patterns locally.
 * 
 * Hardware:
 *   - ESP32-S3 Mini
 *   - WS2812B-2020 RGB LEDs (data pin: GPIO 8)
 *   - Vibration Motor (pin: GPIO 4) — simple on/off via transistor
 *     OR DRV2605L via I2C (SDA=GPIO 5, SCL=GPIO 6) — uncomment DRV section
 *
 * BLE Protocol (Nordic UART Service):
 *   - Receives string "P:<id>" on RX characteristic (e.g. "P:1", "P:42")
 *   - ESP32 looks up the ID in its local pattern table and executes
 *   - Also accepts "VIBRATE" for simple haptic test
 *
 * Libraries needed:
 *   - Adafruit_NeoPixel
 *   - BLE (built into ESP32 Arduino core)
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <Adafruit_NeoPixel.h>

// ─── Pin Configuration ───────────────────────────────────────
#define LED_PIN       8       // WS2812B data pin
#define NUM_LEDS      4       // Number of WS2812B LEDs
#define MOTOR_PIN     4       // Vibration motor (via transistor/MOSFET)

// ─── BLE Configuration (Nordic UART Service) ────────────────
#define SERVICE_UUID           "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_UUID_RX "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_UUID_TX "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
#define DEVICE_NAME            "Aditya-Haptic-Band"

// ─── Objects ─────────────────────────────────────────────────
Adafruit_NeoPixel strip(NUM_LEDS, LED_PIN, NEO_GRB + NEO_KHZ800);

BLEServer *pServer = NULL;
BLECharacteristic *pTxCharacteristic;
bool deviceConnected = false;
bool oldDeviceConnected = false;
volatile uint8_t pendingPattern = 0;

// ─── Pattern Definition ─────────────────────────────────────
enum LedEffect {
  LED_OFF, LED_SOLID, LED_PULSE, LED_STROBE, LED_DOUBLE_FLASH,
  LED_TRIPLE_FLASH, LED_BREATHING, LED_WAVE, LED_SOS,
  LED_RAINBOW_WAVE, LED_RAINBOW_STROBE, LED_ALTERNATE
};

enum VibEffect {
  VIB_OFF, VIB_GENTLE, VIB_STRONG, VIB_DOUBLE_TAP, VIB_TRIPLE_TAP,
  VIB_RAPID_BUZZ, VIB_LONG_HOLD, VIB_HEARTBEAT, VIB_ESCALATE
};

struct Pattern {
  uint8_t    id;
  LedEffect  led;
  uint8_t    r, g, b;
  uint8_t    r2, g2, b2;     // second color (for alternate)
  VibEffect  vib;
};

// ─── 50 Pattern Catalog ─────────────────────────────────────
// Matches patterns_catalog.json exactly by ID
const Pattern PATTERNS[] = {
  // ID  LED effect         R    G    B    R2   G2   B2   Vibration
  { 1,  LED_STROBE,        255,   0,   0,   0,   0,   0, VIB_STRONG},
  { 2,  LED_SOLID,         255,   0,   0,   0,   0,   0, VIB_RAPID_BUZZ},
  { 3,  LED_SOS,           255,   0,   0,   0,   0,   0, VIB_ESCALATE},
  { 4,  LED_DOUBLE_FLASH,  255,   0,   0,   0,   0,   0, VIB_DOUBLE_TAP},
  { 5,  LED_BREATHING,     255,   0,   0,   0,   0,   0, VIB_HEARTBEAT},

  { 6,  LED_STROBE,        255, 100,   0,   0,   0,   0, VIB_STRONG},
  { 7,  LED_DOUBLE_FLASH,  255, 100,   0,   0,   0,   0, VIB_TRIPLE_TAP},
  { 8,  LED_PULSE,         255, 100,   0,   0,   0,   0, VIB_DOUBLE_TAP},
  { 9,  LED_WAVE,          255, 100,   0,   0,   0,   0, VIB_ESCALATE},
  {10,  LED_BREATHING,     255, 100,   0,   0,   0,   0, VIB_GENTLE},

  {11,  LED_STROBE,        255, 180,   0,   0,   0,   0, VIB_RAPID_BUZZ},
  {12,  LED_TRIPLE_FLASH,  255, 180,   0,   0,   0,   0, VIB_STRONG},
  {13,  LED_PULSE,         255, 180,   0,   0,   0,   0, VIB_HEARTBEAT},
  {14,  LED_DOUBLE_FLASH,  255, 180,   0,   0,   0,   0, VIB_GENTLE},
  {15,  LED_SOLID,         255, 180,   0,   0,   0,   0, VIB_LONG_HOLD},

  {16,  LED_STROBE,          0, 255,   0,   0,   0,   0, VIB_DOUBLE_TAP},
  {17,  LED_PULSE,           0, 255,   0,   0,   0,   0, VIB_GENTLE},
  {18,  LED_BREATHING,       0, 255,   0,   0,   0,   0, VIB_OFF},
  {19,  LED_WAVE,            0, 255,   0,   0,   0,   0, VIB_TRIPLE_TAP},
  {20,  LED_SOLID,           0, 255,   0,   0,   0,   0, VIB_HEARTBEAT},

  {21,  LED_STROBE,          0, 100, 255,   0,   0,   0, VIB_STRONG},
  {22,  LED_PULSE,           0, 100, 255,   0,   0,   0, VIB_DOUBLE_TAP},
  {23,  LED_BREATHING,       0, 100, 255,   0,   0,   0, VIB_GENTLE},
  {24,  LED_DOUBLE_FLASH,    0, 100, 255,   0,   0,   0, VIB_RAPID_BUZZ},
  {25,  LED_WAVE,            0, 100, 255,   0,   0,   0, VIB_LONG_HOLD},

  {26,  LED_STROBE,        150,   0, 255,   0,   0,   0, VIB_ESCALATE},
  {27,  LED_PULSE,         150,   0, 255,   0,   0,   0, VIB_HEARTBEAT},
  {28,  LED_TRIPLE_FLASH,  150,   0, 255,   0,   0,   0, VIB_DOUBLE_TAP},
  {29,  LED_BREATHING,     150,   0, 255,   0,   0,   0, VIB_GENTLE},
  {30,  LED_SOLID,         150,   0, 255,   0,   0,   0, VIB_STRONG},

  {31,  LED_STROBE,          0, 255, 200,   0,   0,   0, VIB_TRIPLE_TAP},
  {32,  LED_PULSE,           0, 255, 200,   0,   0,   0, VIB_STRONG},
  {33,  LED_DOUBLE_FLASH,    0, 255, 200,   0,   0,   0, VIB_GENTLE},
  {34,  LED_BREATHING,       0, 255, 200,   0,   0,   0, VIB_DOUBLE_TAP},
  {35,  LED_WAVE,            0, 255, 200,   0,   0,   0, VIB_OFF},

  {36,  LED_STROBE,        255,  50, 150,   0,   0,   0, VIB_RAPID_BUZZ},
  {37,  LED_PULSE,         255,  50, 150,   0,   0,   0, VIB_DOUBLE_TAP},
  {38,  LED_TRIPLE_FLASH,  255,  50, 150,   0,   0,   0, VIB_HEARTBEAT},
  {39,  LED_BREATHING,     255,  50, 150,   0,   0,   0, VIB_GENTLE},
  {40,  LED_SOLID,         255,  50, 150,   0,   0,   0, VIB_LONG_HOLD},

  {41,  LED_STROBE,        255, 255, 255,   0,   0,   0, VIB_ESCALATE},
  {42,  LED_TRIPLE_FLASH,  255, 255, 255,   0,   0,   0, VIB_STRONG},
  {43,  LED_PULSE,         255, 255, 255,   0,   0,   0, VIB_DOUBLE_TAP},
  {44,  LED_BREATHING,     255, 255, 255,   0,   0,   0, VIB_GENTLE},
  {45,  LED_SOS,           255, 255, 255,   0,   0,   0, VIB_RAPID_BUZZ},

  {46,  LED_RAINBOW_WAVE,    0,   0,   0,   0,   0,   0, VIB_TRIPLE_TAP},
  {47,  LED_RAINBOW_STROBE,  0,   0,   0,   0,   0,   0, VIB_STRONG},
  {48,  LED_ALTERNATE,     255,   0,   0,   0, 100, 255, VIB_RAPID_BUZZ},
  {49,  LED_ALTERNATE,     255, 180,   0, 255,   0,   0, VIB_ESCALATE},
  {50,  LED_OFF,             0,   0,   0,   0,   0,   0, VIB_OFF},
};

const int NUM_PATTERNS = sizeof(PATTERNS) / sizeof(PATTERNS[0]);

// ─── Sound Class → Pattern Mapping ──────────────────────────
// Maps sound class ID (from sounds.json) to pattern ID
struct SoundMapping {
  uint8_t classId;
  uint8_t patternId;
};

const SoundMapping SOUND_MAP[] = {
  {1, 1},    // siren      → Pattern 1 (Red Strobe + Strong)
  {2, 11},   // doorbell   → Pattern 11 (Amber Strobe + Rapid Buzz)
  {3, 41},   // alarm_clock→ Pattern 41 (White Strobe + Escalating)
  {4, 13},   // name_call  → Pattern 13 (Amber Pulse + Heartbeat)
  {5, 42},   // car_horn   → Pattern 42 (White Triple Flash + Strong)
  {6, 28},   // barking    → Pattern 28 (Purple Triple Flash + Double Tap)
};
const int NUM_SOUND_MAPS = sizeof(SOUND_MAP) / sizeof(SOUND_MAP[0]);

uint8_t patternForSound(uint8_t classId) {
  for (int i = 0; i < NUM_SOUND_MAPS; i++) {
    if (SOUND_MAP[i].classId == classId) {
      return SOUND_MAP[i].patternId;
    }
  }
  return 17;  // Default: Green Pulse + Gentle
}

// ─── BLE Callbacks ──────────────────────────────────────────

class MyServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* pServer) {
    deviceConnected = true;
    Serial.println("[BLE] PC Connected!");
  }
  void onDisconnect(BLEServer* pServer) {
    deviceConnected = false;
    Serial.println("[BLE] PC Disconnected. Restarting Advertising...");
    pServer->getAdvertising()->start();
  }
};

class MyCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* pCharacteristic) {
    String rxValue = pCharacteristic->getValue();

    if (rxValue.length() > 0) {
      Serial.print("[BLE] Received: ");
      Serial.println(rxValue);

      // Parse "S:<id>" — sound class ID from detection
      if (rxValue.startsWith("S:")) {
        int classId = rxValue.substring(2).toInt();
        uint8_t pid = patternForSound((uint8_t)classId);
        pendingPattern = pid;
        Serial.printf("[BLE] Sound class %d -> Pattern %d\n", classId, pid);
      }
      // Parse "P:<id>" — direct pattern control
      else if (rxValue.startsWith("P:")) {
        int patternId = rxValue.substring(2).toInt();
        if (patternId >= 1 && patternId <= 50) {
          pendingPattern = (uint8_t)patternId;
          Serial.printf("[BLE] Direct pattern ID: %d\n", patternId);
        }
      }
      // Legacy: simple VIBRATE command
      else if (rxValue == "VIBRATE") {
        Serial.println("[BLE] Action: Simple vibrate");
        pendingPattern = 2;
      }
    }
  }
};

// ─── LED Effect Functions ───────────────────────────────────

void setAllLeds(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < NUM_LEDS; i++) {
    strip.setPixelColor(i, strip.Color(r, g, b));
  }
  strip.show();
}

void ledsOff() {
  setAllLeds(0, 0, 0);
}

void ledSolid(uint8_t r, uint8_t g, uint8_t b, uint16_t duration) {
  setAllLeds(r, g, b);
  delay(duration);
  ledsOff();
}

void ledStrobe(uint8_t r, uint8_t g, uint8_t b, int flashes, uint16_t onMs, uint16_t offMs) {
  for (int i = 0; i < flashes; i++) {
    setAllLeds(r, g, b);
    delay(onMs);
    ledsOff();
    delay(offMs);
  }
}

void ledPulse(uint8_t r, uint8_t g, uint8_t b, int cycles, uint16_t periodMs) {
  uint16_t halfPeriod = periodMs / 2;
  int steps = 20;
  uint16_t stepDelay = halfPeriod / steps;
  for (int c = 0; c < cycles; c++) {
    for (int i = 0; i <= steps; i++) {
      float f = (float)i / steps;
      setAllLeds(r * f, g * f, b * f);
      delay(stepDelay);
    }
    for (int i = steps; i >= 0; i--) {
      float f = (float)i / steps;
      setAllLeds(r * f, g * f, b * f);
      delay(stepDelay);
    }
  }
}

void ledDoubleFlash(uint8_t r, uint8_t g, uint8_t b) {
  for (int rep = 0; rep < 3; rep++) {
    setAllLeds(r, g, b); delay(80);
    ledsOff(); delay(80);
    setAllLeds(r, g, b); delay(80);
    ledsOff(); delay(400);
  }
}

void ledTripleFlash(uint8_t r, uint8_t g, uint8_t b) {
  for (int rep = 0; rep < 2; rep++) {
    for (int f = 0; f < 3; f++) {
      setAllLeds(r, g, b); delay(70);
      ledsOff(); delay(70);
    }
    delay(400);
  }
}

void ledBreathing(uint8_t r, uint8_t g, uint8_t b, int cycles) {
  int steps = 40;
  for (int c = 0; c < cycles; c++) {
    for (int i = 0; i <= steps; i++) {
      float f = sin((float)i / steps * PI);
      setAllLeds(r * f, g * f, b * f);
      delay(30);
    }
    delay(200);
  }
}

void ledWave(uint8_t r, uint8_t g, uint8_t b) {
  for (int rep = 0; rep < 3; rep++) {
    for (int i = 0; i < NUM_LEDS; i++) {
      strip.setPixelColor(i, strip.Color(r, g, b));
      strip.show();
      delay(100);
    }
    delay(150);
    for (int i = NUM_LEDS - 1; i >= 0; i--) {
      strip.setPixelColor(i, strip.Color(0, 0, 0));
      strip.show();
      delay(100);
    }
    delay(100);
  }
}

void ledSOS(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < 3; i++) { setAllLeds(r,g,b); delay(100); ledsOff(); delay(100); }
  delay(200);
  for (int i = 0; i < 3; i++) { setAllLeds(r,g,b); delay(300); ledsOff(); delay(100); }
  delay(200);
  for (int i = 0; i < 3; i++) { setAllLeds(r,g,b); delay(100); ledsOff(); delay(100); }
}

void ledRainbowWave() {
  for (int j = 0; j < 256; j += 4) {
    for (int i = 0; i < NUM_LEDS; i++) {
      uint8_t pos = (i * 256 / NUM_LEDS + j) & 0xFF;
      if (pos < 85) { strip.setPixelColor(i, strip.Color(pos*3, 255-pos*3, 0)); }
      else if (pos < 170) { pos -= 85; strip.setPixelColor(i, strip.Color(255-pos*3, 0, pos*3)); }
      else { pos -= 170; strip.setPixelColor(i, strip.Color(0, pos*3, 255-pos*3)); }
    }
    strip.show();
    delay(10);
  }
  ledsOff();
}

void ledRainbowStrobe() {
  uint8_t colors[][3] = {{255,0,0},{255,180,0},{0,255,0},{0,100,255},{150,0,255}};
  for (int i = 0; i < 10; i++) {
    int c = i % 5;
    setAllLeds(colors[c][0], colors[c][1], colors[c][2]);
    delay(80);
    ledsOff();
    delay(40);
  }
}

void ledAlternate(uint8_t r1, uint8_t g1, uint8_t b1, uint8_t r2, uint8_t g2, uint8_t b2) {
  for (int rep = 0; rep < 6; rep++) {
    setAllLeds(r1, g1, b1); delay(150);
    setAllLeds(r2, g2, b2); delay(150);
  }
  ledsOff();
}

// ─── Vibration Functions (simple motor via GPIO) ────────────

void motorOn()  { digitalWrite(MOTOR_PIN, HIGH); }
void motorOff() { digitalWrite(MOTOR_PIN, LOW);  }

void vibOff() {
  motorOff();
}

void vibGentle() {
  motorOn(); delay(80); motorOff();
}

void vibStrong() {
  motorOn(); delay(250); motorOff();
}

void vibDoubleTap() {
  motorOn(); delay(100); motorOff(); delay(100);
  motorOn(); delay(100); motorOff();
}

void vibTripleTap() {
  for (int i = 0; i < 3; i++) {
    motorOn(); delay(80); motorOff(); delay(80);
  }
}

void vibRapidBuzz() {
  for (int i = 0; i < 8; i++) {
    motorOn(); delay(40); motorOff(); delay(30);
  }
}

void vibLongHold() {
  motorOn(); delay(800); motorOff();
}

void vibHeartbeat() {
  motorOn(); delay(80);  motorOff(); delay(80);
  motorOn(); delay(150); motorOff(); delay(500);
}

void vibEscalate() {
  // Short → Medium → Long → Buzz
  motorOn(); delay(50);  motorOff(); delay(100);
  motorOn(); delay(100); motorOff(); delay(100);
  motorOn(); delay(200); motorOff(); delay(100);
  motorOn(); delay(300); motorOff();
}

// ─── Execute a vibration effect ─────────────────────────────

void executeVibration(VibEffect vib) {
  switch (vib) {
    case VIB_OFF:        vibOff(); break;
    case VIB_GENTLE:     vibGentle(); break;
    case VIB_STRONG:     vibStrong(); break;
    case VIB_DOUBLE_TAP: vibDoubleTap(); break;
    case VIB_TRIPLE_TAP: vibTripleTap(); break;
    case VIB_RAPID_BUZZ: vibRapidBuzz(); break;
    case VIB_LONG_HOLD:  vibLongHold(); break;
    case VIB_HEARTBEAT:  vibHeartbeat(); break;
    case VIB_ESCALATE:   vibEscalate(); break;
  }
}

// ─── Execute a full pattern ─────────────────────────────────

void executePattern(const Pattern& p) {
  Serial.printf(">>> Executing pattern %d: LED=%d VIB=%d RGB=(%d,%d,%d)\n",
                p.id, p.led, p.vib, p.r, p.g, p.b);

  // Send confirmation back to laptop via TX notify
  if (deviceConnected && pTxCharacteristic) {
    String msg = "ACK:" + String(p.id);
    pTxCharacteristic->setValue(msg);
    pTxCharacteristic->notify();
  }

  // Run vibration first (motor has startup latency)
  executeVibration(p.vib);

  // Run LED effect
  switch (p.led) {
    case LED_OFF:            ledsOff(); break;
    case LED_SOLID:          ledSolid(p.r, p.g, p.b, 1500); break;
    case LED_PULSE:          ledPulse(p.r, p.g, p.b, 3, 800); break;
    case LED_STROBE:         ledStrobe(p.r, p.g, p.b, 8, 60, 60); break;
    case LED_DOUBLE_FLASH:   ledDoubleFlash(p.r, p.g, p.b); break;
    case LED_TRIPLE_FLASH:   ledTripleFlash(p.r, p.g, p.b); break;
    case LED_BREATHING:      ledBreathing(p.r, p.g, p.b, 2); break;
    case LED_WAVE:           ledWave(p.r, p.g, p.b); break;
    case LED_SOS:            ledSOS(p.r, p.g, p.b); break;
    case LED_RAINBOW_WAVE:   ledRainbowWave(); break;
    case LED_RAINBOW_STROBE: ledRainbowStrobe(); break;
    case LED_ALTERNATE:      ledAlternate(p.r, p.g, p.b, p.r2, p.g2, p.b2); break;
  }

  ledsOff();
  motorOff();
}

// ─── Lookup & Execute ───────────────────────────────────────

void runPattern(uint8_t patternId) {
  for (int i = 0; i < NUM_PATTERNS; i++) {
    if (PATTERNS[i].id == patternId) {
      executePattern(PATTERNS[i]);
      return;
    }
  }
  Serial.printf("Unknown pattern ID: %d\n", patternId);
}

// ─── Setup ──────────────────────────────────────────────────

void setup() {
  Serial.begin(115200);
  Serial.println("Sound Feedback Actuator — Starting...");

  // Motor pin
  pinMode(MOTOR_PIN, OUTPUT);
  digitalWrite(MOTOR_PIN, LOW);

  // LED init
  strip.begin();
  strip.setBrightness(80);
  ledsOff();

  // BLE init (Nordic UART Service)
  BLEDevice::init(DEVICE_NAME);
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());

  BLEService* pService = pServer->createService(SERVICE_UUID);

  // TX characteristic (ESP32 → Laptop, notify)
  pTxCharacteristic = pService->createCharacteristic(
    CHARACTERISTIC_UUID_TX,
    BLECharacteristic::PROPERTY_NOTIFY
  );
  pTxCharacteristic->addDescriptor(new BLE2902());

  // RX characteristic (Laptop → ESP32, write)
  BLECharacteristic* pRxCharacteristic = pService->createCharacteristic(
    CHARACTERISTIC_UUID_RX,
    BLECharacteristic::PROPERTY_WRITE
  );
  pRxCharacteristic->setCallbacks(new MyCallbacks());

  pService->start();

  pServer->getAdvertising()->start();
  Serial.println("BLE advertising started. Waiting for connection...");

  // Boot confirmation: quick green flash
  ledStrobe(0, 255, 0, 3, 100, 100);
}

// ─── Loop ───────────────────────────────────────────────────

void loop() {
  // Handle connection state changes
  if (deviceConnected && !oldDeviceConnected) {
    oldDeviceConnected = true;
    // Connection indicator: blue pulse
    ledPulse(0, 100, 255, 1, 600);
    Serial.println("Ready to receive patterns.");
  }
  if (!deviceConnected && oldDeviceConnected) {
    oldDeviceConnected = false;
    // Already handled in onDisconnect callback
  }

  // Execute pending pattern
  if (pendingPattern > 0) {
    uint8_t pid = pendingPattern;
    pendingPattern = 0;
    runPattern(pid);
  }

  delay(10);
}
