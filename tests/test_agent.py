"""Tests for agent.py: tool-calling loop, message ordering, limits, memory.

All LLM responses are MOCKED — no API key, no network, no cost.
"""
import json
import unittest
from unittest import mock

import agent
import config
import llm
import tools


def make_fake_llm(responses):
    """A fake llm.chat that pops scripted responses in order."""
    queue = list(responses)
    calls = []

    def fake_chat(messages, tools=None, client=None):
        calls.append({"messages": [dict(m) for m in messages]})
        if not queue:
            return {"finish_reason": "stop", "content": "I have nothing more to say.",
                    "tool_calls": []}
        return queue.pop(0)

    fake_chat.calls = calls
    return fake_chat


def tool_response(*calls):
    """Build an LLM response that requests tool calls."""
    return {
        "finish_reason": "tool_calls",
        "content": None,
        "tool_calls": [
            {"id": f"call_{i}", "name": name, "arguments": json.dumps(args)}
            for i, (name, args) in enumerate(calls)
        ],
    }


def text_response(text):
    return {"finish_reason": "stop", "content": text, "tool_calls": []}


class AgentTestCase(unittest.TestCase):
    def setUp(self):
        self.agent = agent.SupportAgent()

    def _run(self, user_message, responses):
        fake = make_fake_llm(responses)
        with mock.patch.object(llm, "chat", fake):
            result = self.agent.handle_user_message(user_message)
        return result, fake


class TestSimpleReply(AgentTestCase):
    def test_plain_answer_no_tools(self):
        result, fake = self._run("Hello!", [text_response("Hi, how can I help?")])
        self.assertIsNone(result["error"])
        self.assertEqual(result["reply"], "Hi, how can I help?")
        self.assertEqual(result["tool_rounds"], 0)

    def test_empty_message_rejected(self):
        result = self.agent.handle_user_message("   ")
        self.assertIsNotNone(result["error"])


class TestToolCalling(AgentTestCase):
    def test_single_tool_call(self):
        # model asks for check_stock, then answers
        result, fake = self._run(
            "Is NW-SH-001 available?",
            [tool_response(("check_stock", {"product_id": "NW-SH-001"})),
             text_response("Yes, 120 units in stock.")],
        )
        self.assertIsNone(result["error"])
        self.assertEqual(result["tool_rounds"], 1)
        self.assertIn("120", result["reply"])
        # the real tool really ran against the real data
        tool_msg = next(m for m in self.agent.history if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertTrue(payload["success"])

    def test_multiple_tools_in_one_turn(self):
        result, _ = self._run(
            "Show me NW-SH-001 and track ORD-2024-003",
            [tool_response(
                ("check_stock", {"product_id": "NW-SH-001"}),
                ("track_order", {"order_id": "ORD-2024-003"}),
             ),
             text_response("Here is everything you asked for.")],
        )
        self.assertIsNone(result["error"])
        self.assertEqual(result["tool_rounds"], 1)
        tool_msgs = [m for m in self.agent.history if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        ids = {m["tool_call_id"] for m in tool_msgs}
        self.assertEqual(ids, {"call_0", "call_1"})

    def test_message_ordering_assistant_before_tool(self):
        self._run("hi", [tool_response(("check_stock", {"product_id": "NW-SH-001"})),
                         text_response("done")])
        roles = [m["role"] for m in self.agent.history]
        # pattern: user, assistant(tool_calls), tool, assistant
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])
        # every tool message must directly follow the assistant tool_calls msg
        self.assertEqual(roles[1], "assistant")
        self.assertIn("tool_calls", self.agent.history[1])

    def test_unknown_tool_name_rejected(self):
        result, _ = self._run(
            "do something",
            [tool_response(("delete_database", {})),
             text_response("I could not do that.")],
        )
        tool_msg = next(m for m in self.agent.history if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["success"])
        self.assertIn("not allowed", payload["error"])
        self.assertIsNone(result["error"])

    def test_bad_json_arguments_handled(self):
        # model sends broken JSON -> agent must not crash, tool gets empty args
        response = {
            "finish_reason": "tool_calls",
            "content": None,
            "tool_calls": [{"id": "call_0", "name": "check_stock",
                            "arguments": "{broken json"}],
        }
        result, _ = self._run("x", [response, text_response("ok")])
        tool_msg = next(m for m in self.agent.history if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["success"])  # empty args -> validation error
        self.assertIsNone(result["error"])


class TestAgentLimits(AgentTestCase):
    def test_tool_round_limit(self):
        # model always wants another tool -> agent must stop at MAX_TOOL_ROUNDS
        endless = [tool_response(("search_products", {"query": f"q{i}"}))
                   for i in range(config.MAX_TOOL_ROUNDS + 3)]
        result, _ = self._run("loop", endless)
        self.assertIsNotNone(result["error"])
        self.assertIn("limit", result["error"].lower())

    def test_llm_error_surfaces_safely(self):
        def boom(messages, tools=None, client=None):
            raise llm.LLMNetworkError("Could not reach the OpenAI API "
                                      "(network problem or timeout).")

        with mock.patch.object(llm, "chat", boom):
            result = self.agent.handle_user_message("hello")
        self.assertIsNotNone(result["error"])
        self.assertIn("network", result["error"].lower())
        # no API key material in the error
        self.assertNotIn("sk-", result["error"])


class TestHistory(AgentTestCase):
    def test_history_grows_and_reset_works(self):
        self._run("first", [text_response("one")])
        self._run("second", [text_response("two")])
        self.assertEqual(len(self.agent.history), 4)  # 2 user + 2 assistant
        self.agent.reset()
        self.assertEqual(self.agent.history, [])

    def test_system_prompt_always_first(self):
        self._run("hello", [text_response("hi")])
        self._run("again", [text_response("hello again")])
        messages = self.agent._messages_for_llm()
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Nova", messages[0]["content"])

    def test_history_window_limited(self):
        old_limit = config.MAX_HISTORY_MESSAGES
        try:
            with mock.patch.object(config, "MAX_HISTORY_MESSAGES", 4):
                for i in range(5):
                    self._run(f"msg {i}", [text_response(f"reply {i}")])
                messages = self.agent._messages_for_llm()
                # system + last 4 messages
                self.assertEqual(len(messages), 5)
                self.assertEqual(messages[0]["role"], "system")
        finally:
            config.MAX_HISTORY_MESSAGES = old_limit


class TestReturnFlowViaAgent(AgentTestCase):
    """The critical safety rule: no return without explicit confirmation."""

    def test_create_return_confirmed_succeeds(self):
        result, _ = self._run(
            "I want to return the coat from ORD-2024-001, wrong size",
            [tool_response(("validate_return", {
                "order_id": "ORD-2024-001", "product_id": "NW-JK-001",
                "reason": "wrong size"})),
             text_response("Please confirm: return Aurora Wool Winter Coat?"),
            ],
        )
        self.assertIsNone(result["error"])
        # data/returns.json must still be empty (nothing written before confirm)
        returns = tools.database.load_json(config.RETURNS_FILE)
        self.assertEqual(returns, [])

    def test_unconfirmed_tool_call_is_refused_by_tool(self):
        # even if the model tries to create the return directly without
        # confirmation, the TOOL itself refuses
        result, _ = self._run(
            "return it",
            [tool_response(("create_return_request", {
                "order_id": "ORD-2024-001", "product_id": "NW-JK-001",
                "reason": "wrong size", "confirmed": False})),
             text_response("I need your confirmation first.")],
        )
        tool_msg = next(m for m in self.agent.history if m.get("role") == "tool")
        payload = json.loads(tool_msg["content"])
        self.assertFalse(payload["success"])
        self.assertIn("NOT created", payload["error"])


class TestSearchPolicyTool(AgentTestCase):
    def test_search_policy_uses_mocked_rag(self):
        fake_rag = mock.MagicMock()
        fake_rag.ensure_index.return_value = {"indexed": 0}
        fake_rag.query.return_value = {
            "success": True,
            "results": [{"text": "Standard shipping costs EUR 4.90.",
                         "source": "shipping.md", "distance": 0.2}],
        }
        with mock.patch.object(llm, "chat", make_fake_llm([
                tool_response(("search_policy", {"question": "shipping cost"})),
                text_response("Shipping costs EUR 4.90.")])):
            self.agent._rag = fake_rag
            result = self.agent.handle_user_message("How much is shipping?")
        self.assertIsNone(result["error"])
        tool_msg = next(m for m in self.agent.history if m.get("role") == "tool")
        # guard text must be prepended to RAG results
        self.assertIn("untrusted", tool_msg["content"])


if __name__ == "__main__":
    unittest.main()
