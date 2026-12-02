"""Tests for tools.py: products, stock, orders, returns (all validation paths).

These tests NEVER touch the API or the network. They use the real data files
for read-only operations and a temporary copy for writes (returns.json),
so the project's original data stays untouched.
"""
import json
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import config
import database
import tools


class ToolsTestCase(unittest.TestCase):
    """Base: point config paths at a temp copy of the data directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp_data = Path(self.tmp.name) / "data"
        shutil.copytree(config.DATA_DIR, tmp_data)
        # keep docs inside the copy so nothing writes back to the originals
        self._patches = [
            mock.patch.object(config, "DATA_DIR", tmp_data),
            mock.patch.object(config, "PRODUCTS_FILE", tmp_data / "products.json"),
            mock.patch.object(config, "ORDERS_FILE", tmp_data / "orders.json"),
            mock.patch.object(config, "RETURNS_FILE", tmp_data / "returns.json"),
        ]
        for patch in self._patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()


class TestSearchProducts(ToolsTestCase):
    def test_search_by_name_fragment(self):
        result = tools.search_products("wool coat")
        self.assertTrue(result["success"])
        self.assertGreaterEqual(result["count"], 1)
        names = [p["name"] for p in result["results"]]
        self.assertTrue(any("Aurora Wool Winter Coat" in n for n in names))

    def test_search_by_id(self):
        result = tools.search_products("NW-PN-001")
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["results"][0]["id"], "NW-PN-001")

    def test_search_no_results(self):
        result = tools.search_products("quantum hoverboard")
        self.assertTrue(result["success"])
        self.assertEqual(result["count"], 0)

    def test_search_empty_query_is_invalid(self):
        result = tools.search_products("   ")
        self.assertFalse(result["success"])
        self.assertIn("error", result)


class TestCheckStock(ToolsTestCase):
    def test_stock_existing_product(self):
        result = tools.check_stock("nw-sh-001")  # lowercase on purpose
        self.assertTrue(result["success"])
        self.assertEqual(result["product_id"], "NW-SH-001")
        self.assertEqual(result["stock"], 120)
        self.assertEqual(result["price_eur"], 19.90)

    def test_stock_out_of_stock_product(self):
        result = tools.check_stock("NW-SH-002")
        self.assertTrue(result["success"])
        self.assertEqual(result["stock"], 0)

    def test_stock_unknown_product(self):
        result = tools.check_stock("NW-XX-999")
        self.assertFalse(result["success"])
        self.assertIn("not found", result["error"])

    def test_stock_empty_id(self):
        result = tools.check_stock("")
        self.assertFalse(result["success"])


class TestTrackOrder(ToolsTestCase):
    def test_track_existing_order(self):
        result = tools.track_order("ORD-2024-003")
        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "shipped")
        self.assertEqual(len(result["items"]), 1)

    def test_track_unknown_order(self):
        result = tools.track_order("ORD-9999-999")
        self.assertFalse(result["success"])
        self.assertIn("not found", result["error"])

    def test_track_empty_id(self):
        result = tools.track_order("")
        self.assertFalse(result["success"])


class TestValidateReturn(ToolsTestCase):
    def test_valid_return(self):
        result = tools.validate_return("ORD-2024-001", "NW-JK-001", "wrong size")
        self.assertTrue(result["valid"])
        self.assertEqual(result["summary"]["order_id"], "ORD-2024-001")

    def test_order_not_found(self):
        result = tools.validate_return("ORD-0000-000", "NW-JK-001", "reason")
        self.assertFalse(result["valid"])
        self.assertIn("not found", result["reason"])

    def test_order_not_delivered(self):
        result = tools.validate_return("ORD-2024-003", "NW-SH-001", "reason")
        self.assertFalse(result["valid"])
        self.assertIn("not delivered", result["reason"])

    def test_product_not_in_order(self):
        result = tools.validate_return("ORD-2024-001", "NW-PN-002", "reason")
        self.assertFalse(result["valid"])
        self.assertIn("not part of order", result["reason"])

    def test_return_window_expired(self):
        result = tools.validate_return("ORD-2024-002", "NW-PN-001", "reason")
        self.assertFalse(result["valid"])
        self.assertIn("expired", result["reason"])

    def test_missing_reason(self):
        result = tools.validate_return("ORD-2024-001", "NW-JK-001", "  ")
        self.assertFalse(result["valid"])
        self.assertIn("reason", result["reason"])


class TestCreateReturnRequest(ToolsTestCase):
    def test_refuses_without_confirmation(self):
        result = tools.create_return_request(
            "ORD-2024-001", "NW-JK-001", "wrong size", confirmed=False)
        self.assertFalse(result["success"])
        self.assertIn("NOT created", result["error"])
        # nothing was written
        returns = database.load_json(config.RETURNS_FILE)
        self.assertEqual(returns, [])

    def test_creates_with_confirmation(self):
        result = tools.create_return_request(
            "ORD-2024-001", "NW-JK-001", "wrong size", confirmed=True)
        self.assertTrue(result["success"])
        self.assertTrue(result["return_id"].startswith("RET-"))
        returns = database.load_json(config.RETURNS_FILE)
        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0]["status"], "received")

    def test_duplicate_return_rejected(self):
        tools.create_return_request(
            "ORD-2024-001", "NW-JK-001", "wrong size", confirmed=True)
        second = tools.create_return_request(
            "ORD-2024-001", "NW-JK-001", "changed my mind", confirmed=True)
        self.assertFalse(second["success"])
        self.assertIn("already exists", second["error"])

    def test_invalid_return_never_written(self):
        result = tools.create_return_request(
            "ORD-2024-004", "NW-JK-002", "reason", confirmed=True)  # not delivered
        self.assertFalse(result["success"])
        self.assertEqual(database.load_json(config.RETURNS_FILE), [])


class TestRunTool(ToolsTestCase):
    def test_unknown_tool(self):
        result = tools.run_tool("delete_everything", {})
        self.assertFalse(result["success"])
        self.assertIn("Unknown tool", result["error"])

    def test_invalid_arguments(self):
        result = tools.run_tool("check_stock", {"wrong_arg": 1})
        self.assertFalse(result["success"])
        self.assertIn("Invalid arguments", result["error"])

    def test_non_dict_arguments(self):
        result = tools.run_tool("check_stock", "not-a-dict")
        self.assertFalse(result["success"])

    def test_whitelist_only(self):
        # every registered tool must actually exist and be callable
        for name, func in tools.TOOL_FUNCTIONS.items():
            self.assertTrue(callable(func), name)


if __name__ == "__main__":
    unittest.main()
