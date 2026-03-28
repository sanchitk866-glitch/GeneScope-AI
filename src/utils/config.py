import os
import yaml
from pathlib import Path

def load_config(config_path: str = "config.yaml") -> dict:
    """Load the YAML configuration file."""
    if not os.path.exists(config_path):
        # Fallback to search in root if called from inner modules
        root_config = Path(__file__).resolve().parent.parent.parent / "config.yaml"
        if root_config.exists():
            config_path = str(root_config)
        else:
            raise FileNotFoundError(f"Configuration file not found at {config_path} or {root_config}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

# Load default config singleton
CONFIG = load_config()
