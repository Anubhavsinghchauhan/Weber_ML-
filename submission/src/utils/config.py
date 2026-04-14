"""
Configuration management for StreamFlix Recommendation System.

Loads and provides access to all configuration parameters from model_config.yaml.
"""

import os
import yaml
from typing import Any, Dict


_CONFIG_CACHE: Dict[str, Any] = {}


def get_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to config YAML. Defaults to config/model_config.yaml
                     relative to the submission directory.
    
    Returns:
        Dictionary of configuration parameters.
    """
    global _CONFIG_CACHE
    
    if _CONFIG_CACHE:
        return _CONFIG_CACHE
    
    if config_path is None:
        # Resolve relative to this file's location
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(base_dir, "config", "model_config.yaml")
    
    with open(config_path, "r") as f:
        _CONFIG_CACHE = yaml.safe_load(f)
    
    return _CONFIG_CACHE


def get_data_paths(config: Dict[str, Any] = None) -> Dict[str, str]:
    """Get resolved data file paths.
    
    Returns:
        Dictionary mapping dataset names to absolute file paths.
    """
    if config is None:
        config = get_config()
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, config["data"]["raw_data_dir"])
    processed_dir = os.path.join(base_dir, config["data"]["processed_data_dir"])
    models_dir = os.path.join(base_dir, config["data"]["models_dir"])
    
    return {
        "user_profiles": os.path.join(raw_dir, "user_profiles.csv"),
        "content_catalog": os.path.join(raw_dir, "content_catalog.csv"),
        "viewing_history": os.path.join(raw_dir, "viewing_history.csv"),
        "real_time_session": os.path.join(raw_dir, "real_time_session.csv"),
        "content_embeddings": os.path.join(raw_dir, "content_embeddings.npy"),
        "processed_dir": processed_dir,
        "models_dir": models_dir,
    }


# Genre columns in user_profiles.csv
GENRE_COLUMNS = [
    "pref_action", "pref_drama", "pref_comedy", "pref_thriller",
    "pref_scifi", "pref_documentary", "pref_horror", "pref_animation",
    "pref_romance", "pref_fantasy"
]

# Genre names (matching GENRE_COLUMNS order)
GENRE_NAMES = [
    "Action", "Drama", "Comedy", "Thriller",
    "Sci-Fi", "Documentary", "Horror", "Animation",
    "Romance", "Fantasy"
]

# Device types
DEVICE_TYPES = ["mobile", "smart_tv", "tablet", "laptop", "web"]

# Time of day bins
TIME_OF_DAY_BINS = ["morning", "afternoon", "evening", "night"]

# Content types
CONTENT_TYPES = ["movie", "series", "documentary", "special"]
