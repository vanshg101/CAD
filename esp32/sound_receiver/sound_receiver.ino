/*
 * ESP32-S3 Mini — BLE Sound ID Receiver (Serial Only)
 * 
 * NO hardware needed — just ESP32 + USB cable.
 * Receives sound class IDs from laptop and prints to Serial Monitor.
 * 
 * Flash this, open Serial Monitor at 115200 baud,
 * then click "Connect ESP32" in the app.
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// BLE config — matches laptop app
#define SERVICE_UUID           "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_UUID_RX "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_UUID_TX "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
#define DEVICE_NAME            "Aditya-Haptic-Band"

BLEServer* pServer = NULL;
BLECharacteristic* pTxCharacteristic;
bool deviceConnected = false;
bool oldDeviceConnected = false;

// ─── Sound Details Table ────────────────────────────────────
// Matches sounds.json + patterns_catalog.json assignments

struct SoundInfo {
  uint8_t     id;
  const char* name;
  uint8_t     patternId;
  const char* colorName;
  uint8_t     r, g, b;
  const char* ledEffect;
  const char* vibPattern;
  const char* urgency;
};

const SoundInfo SOUNDS[] = {
  { 1, "SIREN",       1,  "RED",    255,   0,   0, "Strobe",       "Strong Pulse",    "CRITICAL" },
  { 2, "DOORBELL",   11,  "AMBER",  255, 180,   0, "Strobe",       "Rapid Buzz",      "CRITICAL" },
  { 3, "ALARM CLOCK",41,  "WHITE",  255, 255, 255, "Strobe",       "Escalating",      "CRITICAL" },
  { 4, "NAME CALL",  13,  "AMBER",  255, 180,   0, "Pulse",        "Heartbeat",       "MEDIUM"   },
  { 5, "CAR HORN",   42,  "WHITE",  255, 255, 255, "Triple Flash", "Strong Pulse",    "HIGH"     },
  { 6, "BARKING",    28,  "PURPLE", 150,   0, 255, "Triple Flash", "Double Tap",      "MEDIUM"   },
};
const int NUM_SOUNDS = sizeof(SOUNDS) / sizeof(SOUNDS[0]);

const SoundInfo* findSound(int id) {
  for (int i = 0; i < NUM_SOUNDS; i++) {
    if (SOUNDS[i].id == id) return &SOUNDS[i];
  }
  return NULL;
}

// ─── BLE Callbacks ──────────────────────────────────────────

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* pServer) {
    deviceConnected = true;
    Serial.println();
    Serial.println("╔══════════════════════════════╗");
    Serial.println("║   LAPTOP CONNECTED VIA BLE   ║");
    Serial.println("╚══════════════════════════════╝");
    Serial.println();
  }
  void onDisconnect(BLEServer* pServer) {
    deviceConnected = false;
    Serial.println();
    Serial.println("[BLE] Laptop disconnected. Re-advertising...");
    pServer->getAdvertising()->start();
  }
};

class RxCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* pCharacteristic) {
    String rxValue = pCharacteristic->getValue();

    if (rxValue.length() > 0) {

      if (rxValue.startsWith("S:")) {
        int id = rxValue.substring(2).toInt();
        const SoundInfo* s = findSound(id);

        Serial.println();
        Serial.println("╔══════════════════════════════════════════╗");
        Serial.println("║          SOUND DETECTED!                 ║");
        Serial.println("╠══════════════════════════════════════════╣");

        if (s != NULL) {
          Serial.printf("║  Sound:     %-28s ║\n", s->name);
          Serial.printf("║  Class ID:  %-28d ║\n", s->id);
          Serial.printf("║  Urgency:   %-28s ║\n", s->urgency);
          Serial.println("╠──────────────────────────────────────────╣");
          Serial.printf("║  Color:     %-28s ║\n", s->colorName);
          Serial.printf("║  RGB:       (%3d, %3d, %3d)              ║\n", s->r, s->g, s->b);
          Serial.printf("║  LED:       %-28s ║\n", s->ledEffect);
          Serial.printf("║  Vibration: %-28s ║\n", s->vibPattern);
          Serial.printf("║  Pattern #: %-28d ║\n", s->patternId);
        } else {
          Serial.printf("║  Unknown sound ID: %-21d ║\n", id);
        }

        Serial.println("╚══════════════════════════════════════════╝");
        Serial.println();
      }
      else {
        Serial.print("[RX] Other data: ");
        Serial.println(rxValue);
      }
    }
  }
};

// ─── Setup ──────────────────────────────────────────────────

void setup() {
  Serial.begin(115200);
  delay(1000);
  
  Serial.println();
  Serial.println("========================================");
  Serial.println("  Sound Receiver — ESP32-S3 Mini");
  Serial.println("  Serial-only test (no hardware)");
  Serial.println("========================================");
  Serial.println();

  BLEDevice::init(DEVICE_NAME);
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService* pService = pServer->createService(SERVICE_UUID);

  pTxCharacteristic = pService->createCharacteristic(
    CHARACTERISTIC_UUID_TX,
    BLECharacteristic::PROPERTY_NOTIFY
  );
  pTxCharacteristic->addDescriptor(new BLE2902());

  BLECharacteristic* pRxCharacteristic = pService->createCharacteristic(
    CHARACTERISTIC_UUID_RX,
    BLECharacteristic::PROPERTY_WRITE
  );
  pRxCharacteristic->setCallbacks(new RxCallbacks());

  pService->start();
  pServer->getAdvertising()->start();

  Serial.println("[BLE] Device name: " DEVICE_NAME);
  Serial.println("[BLE] Advertising started");
  Serial.println("[BLE] Waiting for laptop to connect...");
  Serial.println();
  Serial.println("Registered sounds:");
  Serial.println("┌────┬──────────────┬────────┬─────────────────┬───────────────┬──────────┐");
  Serial.println("│ ID │ Sound        │ Color  │ LED Effect      │ Vibration     │ Urgency  │");
  Serial.println("├────┼──────────────┼────────┼─────────────────┼───────────────┼──────────┤");
  for (int i = 0; i < NUM_SOUNDS; i++) {
    Serial.printf("│ %2d │ %-12s │ %-6s │ %-15s │ %-13s │ %-8s │\n",
      SOUNDS[i].id, SOUNDS[i].name, SOUNDS[i].colorName,
      SOUNDS[i].ledEffect, SOUNDS[i].vibPattern, SOUNDS[i].urgency);
  }
  Serial.println("└────┴──────────────┴────────┴─────────────────┴───────────────┴──────────┘");
  Serial.println();
}

// ─── Loop ───────────────────────────────────────────────────

void loop() {
  if (deviceConnected && !oldDeviceConnected) {
    oldDeviceConnected = true;
  }
  if (!deviceConnected && oldDeviceConnected) {
    oldDeviceConnected = false;
  }
  delay(10);
}
