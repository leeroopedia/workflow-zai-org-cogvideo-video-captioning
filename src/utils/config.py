"""
Configuration loading and validation.

Loads YAML configuration files and merges with CLI overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "model": {
        "path": "THUDM/cogvlm2-llama3-caption",
        "quantization": 0,
    },
    "video": {
        "strategy": "chat",
        "max_frames": 24,
        "clip_start_sec": 0,
        "clip_end_sec": 60,
    },
    "generation": {
        "prompt": "Please describe this video in detail.",
        "temperature": 0.1,
        "max_new_tokens": 2048,
        "top_k": 1,
        "top_p": 0.1,
        "do_sample": False,
    },
    "output": {
        "dir": "./output",
        "format": "txt",
    },
}


def load_config(config_path: str | None = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, falling back to defaults.

    Args:
        config_path: Path to a YAML configuration file. If None, returns defaults.

    Returns:
        Merged configuration dictionary.
    """
    config = _deep_copy_dict(DEFAULT_CONFIG)

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        logger.info("Loading config from %s", config_path)
        with open(path) as f:
            user_config = yaml.safe_load(f) or {}

        config = _deep_merge(config, user_config)

    return config


def _deep_copy_dict(d: Dict) -> Dict:
    """Create a deep copy of a nested dictionary."""
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _deep_copy_dict(v)
        else:
            result[k] = v
    return result


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base, returning a new dict."""
    result = _deep_copy_dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
