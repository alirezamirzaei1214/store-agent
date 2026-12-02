"""Tests for config.py: validation and safe handling of missing settings."""
import unittest
from unittest import mock

import config


class TestConfigValidation(unittest.TestCase):
    def test_validate_missing_key_raises(self):
        with mock.patch.object(config, "LLM_API_KEY", None):
            with self.assertRaises(config.ConfigError):
                config.validate()

    def test_validate_valid_config_passes(self):
        with mock.patch.object(config, "LLM_API_KEY", "test-key"):
            config.validate()  # should not raise

    def test_validate_bad_provider_raises(self):
        with mock.patch.object(config, "LLM_API_KEY", "test-key"), \
             mock.patch.object(config, "LLM_PROVIDER", "anthropic"):
            with self.assertRaises(config.ConfigError):
                config.validate()

    def test_masked_summary_hides_key(self):
        with mock.patch.object(config, "LLM_API_KEY", "sk-super-secret-123"):
            summary = config.masked_summary()
            self.assertNotIn("sk-super-secret-123", summary)
            self.assertIn("set (hidden)", summary)


class TestConfigPaths(unittest.TestCase):
    def test_paths_exist_and_are_inside_project(self):
        self.assertTrue(config.PROJECT_ROOT.is_dir())
        self.assertTrue(config.DATA_DIR.is_dir())
        self.assertTrue(config.DOCS_DIR.is_dir())
        self.assertTrue(config.PRODUCTS_FILE.parent == config.DATA_DIR)

    def test_data_files_exist(self):
        self.assertTrue(config.PRODUCTS_FILE.exists())
        self.assertTrue(config.ORDERS_FILE.exists())
        self.assertTrue(config.RETURNS_FILE.exists())

    def test_docs_exist(self):
        for name in ("shipping.md", "returns.md", "sizing.md"):
            self.assertTrue((config.DOCS_DIR / name).exists(), f"missing {name}")


if __name__ == "__main__":
    unittest.main()
