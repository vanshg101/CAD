"""
Config mapper — reads config.json and maps predicted class names
to display/feedback parameters.

Architecture: returns a simple data dict that any output layer
(tkinter display, BLE sender, LED controller) can consume.
"""

import json
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("config.json")


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the class → feedback mapping from config.json."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def map_prediction(
    predicted_class: str,
    config: dict | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict:
    """
    Map a predicted class name to its feedback configuration.

    Returns a dict with keys: pattern, intensity, cooldown_ms, class_name.
    Falls back to 'default' entry if the class is not found.
    """
    if config is None:
        config = load_config(config_path)

    # Exact match
    if predicted_class in config:
        entry = config[predicted_class]
    # Fallback to default
    elif "default" in config:
        entry = config["default"]
    else:
        entry = {"pattern": "unknown", "intensity": "low", "cooldown_ms": 2000}

    return {
        "class_name": predicted_class,
        "pattern": entry.get("pattern", "unknown"),
        "intensity": entry.get("intensity", "medium"),
        "cooldown_ms": entry.get("cooldown_ms", 1000),
    }
