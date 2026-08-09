import logging
import os

import yaml


def load_config(config_dir=None):
    """
    Loads and merges data.yaml, models.yaml, and deployment.yaml from the config directory.
    """
    if config_dir is None:
        # Default to project_root/configs
        # This file is src/utils/config_loader.py → root is ../../
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, "../../"))
        config_dir = os.path.join(project_root, "configs")

    config = {}

    files = ["data.yaml", "models.yaml", "deployment.yaml"]

    for filename in files:
        path = os.path.join(config_dir, filename)
        if os.path.exists(path):
            with open(path, "r") as f:
                try:
                    content = yaml.safe_load(f)
                    if content:
                        config.update(content)
                except yaml.YAMLError as e:
                    logging.error(f"Error loading {path}: {e}")
        else:
            logging.warning(f"Config file not found: {path}")

    return config


if __name__ == "__main__":
    # Test loading
    cfg = load_config()
    print(yaml.dump(cfg))
