import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path = "config.json") -> dict[str, Any]:
    
    config_file = Path(path)

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file doesn't exist : {config_file}")

    with config_file.open(mode="r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError("Configuration file must contains JSON object at root !")

    return config
