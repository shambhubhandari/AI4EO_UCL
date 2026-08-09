"""
Unit tests for src/utils/config_loader.py — generic ML project template.
"""
import logging

from src.utils.config_loader import load_config


class TestLoadConfig:
    def test_returns_dict(self):
        cfg = load_config()
        assert isinstance(cfg, dict), "load_config() must return a dict"

    def test_returns_expected_top_level_keys(self):
        """load_config() with the real configs/ dir must return the standard keys."""
        cfg = load_config()
        assert "models" in cfg, "Expected 'models' key in config"
        assert "query" in cfg, "Expected 'query' key in config"
        assert "processing" in cfg, "Expected 'processing' key in config"

    def test_models_section_has_all_classifiers(self):
        cfg = load_config()
        models = cfg.get("models", {})
        for model_type in ("cnn", "rf", "vit", "poly", "nn", "gp"):
            assert model_type in models, f"Expected model type '{model_type}' in models config"

    def test_poly_model_has_degree_and_C(self):
        cfg = load_config()
        poly = cfg["models"]["poly"]
        assert "degree" in poly, "poly config must have 'degree'"
        assert "C" in poly, "poly config must have 'C' (inverse regularization)"

    def test_nonexistent_config_dir_warns_not_raises(self, tmp_path, caplog):
        """
        When pointed at an empty directory (no yaml files), load_config must:
        - return a dict (possibly empty)
        - log at least one WARNING rather than raising an exception
        """
        with caplog.at_level(logging.WARNING, logger="root"):
            cfg = load_config(config_dir=str(tmp_path))

        assert isinstance(cfg, dict), "Expected a dict even when config files are absent"
        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert (
            warning_messages
        ), "Expected at least one WARNING to be logged for missing config files"
        assert any(
            "not found" in msg.lower() for msg in warning_messages
        ), "Warning message should mention 'not found'"
