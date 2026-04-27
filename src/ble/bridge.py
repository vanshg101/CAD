"""
BLE Bridge — sends pattern IDs (1 byte) to ESP32 over Bluetooth Low Energy.

Protocol: Single byte pattern ID
  - Laptop sends 1 byte (pattern_id: 1-50)
  - ESP32 looks up pattern in its local catalog and executes LED + vibration

Both laptop and ESP32 share the same patterns_catalog.json.
User assigns a pattern_id to each sound class in sounds.json.

Uses the `bleak` library for cross-platform BLE Central support.
"""

import asyncio
import json
import struct
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOUNDS_JSON = ROOT / "sounds.json"
PATTERNS_CATALOG = ROOT / "patterns_catalog.json"

# Default UUIDs — Nordic UART Service (matches ESP32 firmware)
DEFAULT_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
DEFAULT_CHAR_UUID    = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"  # RX on ESP32
DEFAULT_DEVICE_NAME  = "Aditya-Haptic-Band"


def load_ble_config(sounds_path: Path = SOUNDS_JSON) -> dict:
    """Load BLE UUIDs from sounds.json."""
    try:
        with open(sounds_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("ble", {})
    except Exception:
        return {}


def load_patterns_catalog(catalog_path: Path = PATTERNS_CATALOG) -> dict:
    """Load the shared pattern catalog."""
    try:
        with open(catalog_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("patterns", {})
    except Exception:
        return {}


def get_pattern_id_for_class(class_name: str, sounds_path: Path = SOUNDS_JSON) -> int | None:
    """Get the assigned pattern_id for a sound class from sounds.json."""
    try:
        with open(sounds_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cls = data.get("classes", {}).get(class_name)
        if cls:
            return cls.get("pattern_id", cls.get("id", None))
        return None
    except Exception:
        return None


class BLEBridge:
    """
    Async BLE bridge to ESP32.

    Sends pattern IDs (1 byte) on each prediction.
    ESP32 executes the pattern locally.
    """

    def __init__(
        self,
        service_uuid: str | None = None,
        char_uuid: str | None = None,
        device_name: str | None = None,
        sounds_path: Path = SOUNDS_JSON,
    ):
        ble_cfg = load_ble_config(sounds_path)
        self.service_uuid = service_uuid or ble_cfg.get("service_uuid", DEFAULT_SERVICE_UUID)
        self.char_uuid = char_uuid or ble_cfg.get("char_uuid", DEFAULT_CHAR_UUID)
        self.device_name = device_name or ble_cfg.get("device_name", DEFAULT_DEVICE_NAME)
        self.sounds_path = sounds_path

        self._client = None
        self._connected = False

    async def scan_and_connect(self, timeout: float = 10.0) -> bool:
        """Scan for ESP32 by device name or service UUID and connect."""
        try:
            from bleak import BleakClient, BleakScanner
        except ImportError:
            print("[BLE] bleak not installed. Run: pip install bleak")
            return False

        device = None

        # Strategy 1: Scan by device name (most reliable)
        print(f"[BLE] Scanning for '{self.device_name}'...")
        device = await BleakScanner.find_device_by_name(
            self.device_name, timeout=timeout
        )

        # Strategy 2: Scan by service UUID as fallback
        if device is None:
            print(f"[BLE] Name scan failed. Trying service UUID {self.service_uuid}...")
            device = await BleakScanner.find_device_by_filter(
                lambda d, adv: self.service_uuid.lower() in [
                    s.lower() for s in (adv.service_uuids or [])
                ],
                timeout=timeout,
            )

        if device is None:
            print("[BLE] No device found. Make sure ESP32 is powered on and advertising.")
            return False

        print(f"[BLE] Found device: {device.name} ({device.address})")
        self._client = BleakClient(device.address)

        try:
            await self._client.connect()
            self._connected = True
            print(f"[BLE] Connected to {device.name}")
            return True
        except Exception as e:
            print(f"[BLE] Connection failed: {e}")
            return False

    async def send_pattern_id(self, pattern_id: int) -> bool:
        """Send pattern ID to the ESP32 as 'P:<id>' string."""
        if not self._connected or self._client is None:
            print("[BLE] Not connected — attempting reconnect...")
            if not await self.scan_and_connect():
                return False

        try:
            # Send as string 'P:<id>' so ESP32 can parse in onWrite
            data = f"P:{pattern_id}".encode("utf-8")
            await self._client.write_gatt_char(self.char_uuid, data)
            print(f"[BLE] Sent pattern ID: {pattern_id}")
            return True
        except Exception as e:
            print(f"[BLE] Write failed: {e}")
            self._connected = False
            return False

    async def send_class_id(self, class_id: int) -> bool:
        """Send sound class ID to the ESP32 as 'S:<id>' string."""
        if not self._connected or self._client is None:
            print("[BLE] Not connected — attempting reconnect...")
            if not await self.scan_and_connect():
                return False

        try:
            data = f"S:{class_id}".encode("utf-8")
            await self._client.write_gatt_char(self.char_uuid, data)
            print(f"[BLE] Sent sound class ID: {class_id}")
            return True
        except Exception as e:
            print(f"[BLE] Write failed: {e}")
            self._connected = False
            return False

    async def send_for_class(self, class_name: str) -> bool:
        """Look up the pattern_id for a class and send it."""
        pid = get_pattern_id_for_class(class_name, self.sounds_path)
        if pid is None:
            print(f"[BLE] No pattern_id for class '{class_name}'")
            return False
        return await self.send_pattern_id(pid)

    async def disconnect(self) -> None:
        """Disconnect from ESP32."""
        if self._client and self._connected:
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._connected = False
            print("[BLE] Disconnected.")

    @property
    def is_connected(self) -> bool:
        return self._connected


class BLEBridgeSync:
    """
    Synchronous wrapper for use from non-async code (prediction callbacks).
    Runs an asyncio event loop in a background thread.
    """

    def __init__(self, **kwargs):
        self._bridge = BLEBridge(**kwargs)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def connect(self, timeout: float = 10.0) -> bool:
        future = asyncio.run_coroutine_threadsafe(
            self._bridge.scan_and_connect(timeout), self._loop
        )
        return future.result(timeout=timeout + 5)

    def send(self, class_name: str) -> bool:
        """Send pattern for a detected class name."""
        future = asyncio.run_coroutine_threadsafe(
            self._bridge.send_for_class(class_name), self._loop
        )
        try:
            return future.result(timeout=5.0)
        except Exception as e:
            print(f"[BLE] Send error: {e}")
            return False

    def send_id(self, class_id: int) -> bool:
        """Send sound class ID to ESP32."""
        future = asyncio.run_coroutine_threadsafe(
            self._bridge.send_class_id(class_id), self._loop
        )
        try:
            return future.result(timeout=5.0)
        except Exception as e:
            print(f"[BLE] Send error: {e}")
            return False

    def disconnect(self) -> None:
        future = asyncio.run_coroutine_threadsafe(
            self._bridge.disconnect(), self._loop
        )
        try:
            future.result(timeout=5.0)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)

    @property
    def is_connected(self) -> bool:
        return self._bridge.is_connected
