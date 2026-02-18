#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// ---------------- UUIDs ----------------
#define SERVICE_UUID          "12345678-1234-1234-1234-123456789abc"
#define CHAR_BUDS_UUID        "aaaaaaaa-0000-1000-8000-00805f9b34fb"
#define CHAR_MOUSE_UUID       "bbbbbbbb-0000-1000-8000-00805f9b34fb"
#define CHAR_KEYBOARD_UUID    "cccccccc-0000-1000-8000-00805f9b34fb"
#define CHAR_CMD_UUID         "dddddddd-0000-1000-8000-00805f9b34fb"  // Receive commands from Central

// ---------------- Device Config ----------------
#define DEVICE_NAME           "BLE_RL_Peripheral"
#define LED_PIN               2       // Onboard LED

// ---------------- Packet Structures ----------------
// Each packet: [seq_num (4B)] [timestamp_ms (4B)] [device_id (1B)] [payload (N B)]
// Total: 9 + payload bytes

struct BudsPacket {
  uint32_t seq_num;
  uint32_t timestamp_ms;
  uint8_t  device_id;       // 0x01 = Buds
  uint8_t  audio_quality;   // 0-100 simulated quality
  uint8_t  buffer_level;    // 0-100 simulated buffer
};

struct MousePacket {
  uint32_t seq_num;
  uint32_t timestamp_ms;
  uint8_t  device_id;       // 0x02 = Mouse
  int8_t   dx;              // Delta X
  int8_t   dy;              // Delta Y
  uint8_t  buttons;         // Button state bitmask
};

struct KeyboardPacket {
  uint32_t seq_num;
  uint32_t timestamp_ms;
  uint8_t  device_id;       // 0x03 = Keyboard
  uint8_t  keycode;         // Simulated keycode
  uint8_t  modifiers;       // Shift, Ctrl, etc.
};

// ---------------- Globals ----------------
BLEServer*         pServer         = nullptr;
BLECharacteristic* pBudsChar       = nullptr;
BLECharacteristic* pMouseChar      = nullptr;
BLECharacteristic* pKeyboardChar   = nullptr;
BLECharacteristic* pCmdChar        = nullptr;

bool     deviceConnected   = false;
bool     oldConnected      = false;

uint32_t budsSeqNum        = 0;
uint32_t mouseSeqNum       = 0;
uint32_t kbdSeqNum         = 0;

// Timing intervals (ms) — updated by RL Central via command
uint32_t budsInterval      = 20;    // Default 20ms (audio)
uint32_t mouseInterval     = 10;    // Default 10ms (HID)
uint32_t kbdInterval       = 50;    // Default 50ms (keyboard)

uint32_t lastBudsSend      = 0;
uint32_t lastMouseSend     = 0;
uint32_t lastKbdSend       = 0;

// Simulated interference (0-100)
uint8_t  interferenceLevel = 10;
uint32_t lastInterferenceUpdate = 0;

// Statistics
uint32_t totalBudsSent     = 0;
uint32_t totalMouseSent    = 0;
uint32_t totalKbdSent      = 0;

// ---------------- Command Parser ----------------
// Command format from Central: "CMD:BUDS:7500" (interval in microseconds)
// Commands: "CMD:BUDS:<us>", "CMD:MOUSE:<us>", "CMD:KBD:<us>", "CMD:INTERFERENCE:<val>"

class CmdCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* pChar) override {
    String val = String(pChar->getValue().c_str());
    Serial.print("[CMD RX] ");
    Serial.println(val);

    if (val.startsWith("CMD:BUDS:")) {
      uint32_t us = val.substring(9).toInt();
      budsInterval = max((uint32_t)7, us / 1000);  // Convert µs → ms, min 7ms
      Serial.printf("  → Buds interval set to %d ms\n", budsInterval);
    }
    else if (val.startsWith("CMD:MOUSE:")) {
      uint32_t us = val.substring(10).toInt();
      mouseInterval = max((uint32_t)7, us / 1000);
      Serial.printf("  → Mouse interval set to %d ms\n", mouseInterval);
    }
    else if (val.startsWith("CMD:KBD:")) {
      uint32_t us = val.substring(8).toInt();
      kbdInterval = max((uint32_t)7, us / 1000);
      Serial.printf("  → Keyboard interval set to %d ms\n", kbdInterval);
    }
    else if (val.startsWith("CMD:INTERFERENCE:")) {
      interferenceLevel = constrain(val.substring(17).toInt(), 0, 100);
      Serial.printf("  → Interference level set to %d\n", interferenceLevel);
    }
  }
};

// ---------------- Connection Callbacks ----------------
class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* pServer) override {
    deviceConnected = true;
    Serial.println("[BLE] Central connected!");
    digitalWrite(LED_PIN, HIGH);
  }
  void onDisconnect(BLEServer* pServer) override {
    deviceConnected = false;
    Serial.println("[BLE] Central disconnected.");
    digitalWrite(LED_PIN, LOW);
  }
};

// ---------------- Setup ----------------
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Serial.println("\n==============================================");
  Serial.println("  BLE RL SCHEDULER - PERIPHERAL NODE");
  Serial.println("==============================================");
  Serial.println("Devices simulated: Buds + Mouse + Keyboard");
  Serial.println("Initializing BLE...");

  BLEDevice::init(DEVICE_NAME);
  BLEDevice::setPower(ESP_PWR_LVL_P9);  // Max TX power

  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  // Create service
  BLEService* pService = pServer->createService(BLEUUID(SERVICE_UUID), 32);

  // --- Buds Characteristic (Notify) ---
  pBudsChar = pService->createCharacteristic(
    CHAR_BUDS_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pBudsChar->addDescriptor(new BLE2902());

  // --- Mouse Characteristic (Notify) ---
  pMouseChar = pService->createCharacteristic(
    CHAR_MOUSE_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pMouseChar->addDescriptor(new BLE2902());

  // --- Keyboard Characteristic (Notify) ---
  pKeyboardChar = pService->createCharacteristic(
    CHAR_KEYBOARD_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pKeyboardChar->addDescriptor(new BLE2902());

  // --- Command Characteristic (Write from Central) ---
  pCmdChar = pService->createCharacteristic(
    CHAR_CMD_UUID,
    BLECharacteristic::PROPERTY_WRITE
  );
  pCmdChar->setCallbacks(new CmdCallbacks());

  pService->start();

  // Start advertising
  BLEAdvertising* pAdv = BLEDevice::getAdvertising();
  pAdv->addServiceUUID(SERVICE_UUID);
  pAdv->setScanResponse(true);
  pAdv->setMinPreferred(0x06);
  pAdv->setMaxPreferred(0x12);
  BLEDevice::startAdvertising();

  Serial.println("Advertising started — waiting for Central...");
  Serial.println("==============================================\n");
}

// ---------------- Simulate Buds Packet ----------------
void sendBudsPacket() {
  if (!deviceConnected) return;

  BudsPacket pkt;
  pkt.seq_num       = budsSeqNum++;
  pkt.timestamp_ms  = millis();
  pkt.device_id     = 0x01;
  // Simulate audio quality degrading with interference
  pkt.audio_quality = constrain(100 - interferenceLevel - random(0, 10), 0, 100);
  pkt.buffer_level  = random(20, 90);

  pBudsChar->setValue((uint8_t*)&pkt, sizeof(pkt));
  pBudsChar->notify();
  totalBudsSent++;
}

// ---------------- Simulate Mouse Packet ----------------
void sendMousePacket() {
  if (!deviceConnected) return;

  MousePacket pkt;
  pkt.seq_num       = mouseSeqNum++;
  pkt.timestamp_ms  = millis();
  pkt.device_id     = 0x02;
  pkt.dx            = random(-10, 10);  // Simulated mouse movement
  pkt.dy            = random(-10, 10);
  pkt.buttons       = 0x00;

  pMouseChar->setValue((uint8_t*)&pkt, sizeof(pkt));
  pMouseChar->notify();
  totalMouseSent++;
}

// ---------------- Simulate Keyboard Packet ----------------
void sendKeyboardPacket() {
  if (!deviceConnected) return;

  KeyboardPacket pkt;
  pkt.seq_num       = kbdSeqNum++;
  pkt.timestamp_ms  = millis();
  pkt.device_id     = 0x03;
  pkt.keycode       = random(4, 40);   // Random HID keycodes
  pkt.modifiers     = 0x00;

  pKeyboardChar->setValue((uint8_t*)&pkt, sizeof(pkt));
  pKeyboardChar->notify();
  totalKbdSent++;
}

// ---------------- Update Interference ----------------
void updateInterference() {
  // Slowly vary interference to simulate real environment
  if (millis() - lastInterferenceUpdate > 5000) {
    // Drift interference ±5 every 5 seconds
    interferenceLevel = constrain(interferenceLevel + random(-5, 6), 5, 60);
    lastInterferenceUpdate = millis();
  }
}

// ---------------- Print Stats ----------------
void printStats() {
  static uint32_t lastPrint = 0;
  if (millis() - lastPrint > 5000) {
    Serial.println("\n--- Peripheral Stats ---");
    Serial.printf("  Buds sent:      %d (interval: %d ms)\n", totalBudsSent, budsInterval);
    Serial.printf("  Mouse sent:     %d (interval: %d ms)\n", totalMouseSent, mouseInterval);
    Serial.printf("  Keyboard sent:  %d (interval: %d ms)\n", totalKbdSent, kbdInterval);
    Serial.printf("  Interference:   %d%%\n", interferenceLevel);
    Serial.printf("  Uptime:         %lu s\n", millis() / 1000);
    Serial.println("------------------------\n");
    lastPrint = millis();
  }
}

// ---------------- Main Loop ----------------
void loop() {
  uint32_t now = millis();

  if (deviceConnected) {
    // Send Buds packets at budsInterval
    if (now - lastBudsSend >= budsInterval) {
      sendBudsPacket();
      lastBudsSend = now;
    }

    // Send Mouse packets at mouseInterval
    if (now - lastMouseSend >= mouseInterval) {
      sendMousePacket();
      lastMouseSend = now;
    }

    // Send Keyboard packets at kbdInterval
    if (now - lastKbdSend >= kbdInterval) {
      sendKeyboardPacket();
      lastKbdSend = now;
    }

    // Update simulated interference
    updateInterference();

    // Print stats periodically
    printStats();
  }

  // Handle reconnection
  if (!deviceConnected && oldConnected) {
    delay(500);
    pServer->startAdvertising();
    Serial.println("[BLE] Restarting advertising...");
    oldConnected = false;
  }
  if (deviceConnected && !oldConnected) {
    oldConnected = true;
  }
}
