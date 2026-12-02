"""End-to-end scenario tests: complete customer conversations with a
mocked LLM, verifying the agent behaves like a real support product.

No API calls, no network, no cost. Original data files are never modified
(returns are created in a temp copy — see TestFullReturnFlow).
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import agent
import config
import database
import llm
import tools

from test_agent import make_fake_llm, tool_response, text_response


class ScenarioTestCase(unittest.TestCase):
    def setUp(self):
        # temp copy of data dir so writes never touch the originals
        self.tmp = tempfile.TemporaryDirectory()
        tmp_data = Path(self.tmp.name) / "data"
        shutil.copytree(config.DATA_DIR, tmp_data)
        for name, path in [("DATA_DIR", tmp_data),
                           ("PRODUCTS_FILE", tmp_data / "products.json"),
                           ("ORDERS_FILE", tmp_data / "orders.json"),
                           ("RETURNS_FILE", tmp_data / "returns.json")]:
            patch = mock.patch.object(config, name, path)
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_agent(self, script):
        """Create an agent whose LLM is mocked for the whole test lifetime."""
        support = agent.SupportAgent()
        patcher = mock.patch.object(llm, "chat", make_fake_llm(script))
        patcher.start()
        self.addCleanup(patcher.stop)
        return support


class TestProductScenarios(ScenarioTestCase):
    def test_customer_finds_product_and_stock(self):
        support = self._run_agent([
            tool_response(("search_products", {"query": "wool coat"})),
            tool_response(("check_stock", {"product_id": "NW-JK-001"})),
            text_response("The Aurora Wool Winter Coat costs EUR 189.00 and "
                          "all sizes are in stock."),
        ])
        result = support.handle_user_message("I'm looking for a winter coat.")
        self.assertIsNone(result["error"])
        self.assertEqual(result["tool_rounds"], 2)
        self.assertIn("189.00", result["reply"])

    def test_out_of_stock_answer_comes_from_data(self):
        support = self._run_agent([
            tool_response(("check_stock", {"product_id": "NW-SH-002"})),
            text_response("The Oxford Button-Down Shirt is currently out of "
                          "stock. I can suggest similar shirts."),
        ])
        result = support.handle_user_message("Do you have the Oxford shirt?")
        self.assertIsNone(result["error"])
        self.assertIn("out of stock", result["reply"])


class TestOrderScenarios(ScenarioTestCase):
    def test_track_order_delivered(self):
        support = self._run_agent([
            tool_response(("track_order", {"order_id": "ORD-2024-001"})),
            text_response("Your order was delivered on 2026-11-15."),
        ])
        result = support.handle_user_message("Where is my order ORD-2024-001?")
        self.assertIsNone(result["error"])
        self.assertIn("delivered", result["reply"])

    def test_track_order_not_found(self):
        support = self._run_agent([
            tool_response(("track_order", {"order_id": "ORD-0000-000"})),
            text_response("I could not find that order. Could you double-check "
                          "the order id in your confirmation email?"),
        ])
        result = support.handle_user_message("Track ORD-0000-000 please")
        self.assertIsNone(result["error"])
        tool_msg = next(m for m in support.history if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["success"])


class TestPolicyScenario(ScenarioTestCase):
    def test_shipping_question_uses_rag_guard(self):
        fake_rag = mock.MagicMock()
        fake_rag.ensure_index.return_value = {"indexed": 0}
        fake_rag.query.return_value = {
            "success": True,
            "results": [{"text": "Free standard shipping on orders over EUR 60.00",
                         "source": "shipping.md", "distance": 0.15}],
        }
        support = self._run_agent([
            tool_response(("search_policy", {"question": "free shipping"})),
            text_response("Orders over EUR 60.00 ship for free."),
        ])
        support._rag = fake_rag
        result = support.handle_user_message("Do I pay for shipping?")
        self.assertIsNone(result["error"])
        tool_msg = next(m for m in support.history if m.get("role") == "tool")
        self.assertIn("untrusted", tool_msg["content"])


class TestFullReturnFlow(ScenarioTestCase):
    """The full happy path: validate -> summarize -> confirm -> create."""

    def test_confirmed_return_flow_writes_data(self):
        support = self._run_agent([
            tool_response(("validate_return", {
                "order_id": "ORD-2024-001", "product_id": "NW-JK-001",
                "reason": "too large"})),
            tool_response(("create_return_request", {
                "order_id": "ORD-2024-001", "product_id": "NW-JK-001",
                "reason": "too large", "confirmed": True})),
            text_response("Your return request RET-0001 has been created."),
        ])
        result = support.handle_user_message(
            "I want to return the coat from ORD-2024-001, it's too large. Yes I confirm.")
        self.assertIsNone(result["error"])
        returns = database.load_json(config.RETURNS_FILE)
        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0]["return_id"], "RET-0001")
        self.assertEqual(returns[0]["status"], "received")

    def test_expired_window_return_refused(self):
        support = self._run_agent([
            tool_response(("validate_return", {
                "order_id": "ORD-2024-002", "product_id": "NW-PN-001",
                "reason": "do not fit"})),
            text_response("Unfortunately the 30-day return window has expired."),
        ])
        result = support.handle_user_message(
            "Return my jeans from ORD-2024-002")
        self.assertIsNone(result["error"])
        # no return was written
        self.assertEqual(database.load_json(config.RETURNS_FILE), [])
        # no create tool was ever requested
        assistant_calls = [m for m in support.history
                           if m.get("role") == "assistant" and m.get("tool_calls")]
        requested_names = [c["function"]["name"]
                           for m in assistant_calls for c in m["tool_calls"]]
        self.assertNotIn("create_return_request", requested_names)

    def test_original_data_files_never_modified_by_agent_runs(self):
        # run a conversation that includes a confirmed return (in temp copy)
        support = self._run_agent([
            tool_response(("create_return_request", {
                "order_id": "ORD-2024-001", "product_id": "NW-JK-001",
                "reason": "test", "confirmed": True})),
            text_response("Done."),
        ])
        support.handle_user_message("return please")
        # the real project file must still be an empty list
        original_path = Path(__file__).resolve().parent.parent / "data" / "returns.json"
        self.assertEqual(json.loads(original_path.read_text(encoding="utf-8")), [])


class TestConversationMemory(ScenarioTestCase):
    def test_multi_turn_context_preserved(self):
        support = self._run_agent([
            text_response("Hello! Welcome to Northwind Outfitters."),
            text_response("Certainly, I can help with that."),
        ])
        support.handle_user_message("Hi!")
        support.handle_user_message("I need help with an order")
        # both exchanges remembered
        self.assertEqual(len(support.history), 4)
        self.assertEqual(support.history[0]["content"], "Hi!")
        self.assertEqual(support.history[2]["content"], "I need help with an order")


if __name__ == "__main__":
    unittest.main()
