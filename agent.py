"""Agent layer: conversation memory, tool-calling loop, final answer.

Responsibility: glue between the customer (main.py), the LLM (llm.py) and
the store tools (tools.py) + RAG (rag.py). Enforces the max tool rounds,
correct message ordering and the confirmation rule for returns.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

import config
import llm
import prompts
import rag
import tools

logger = logging.getLogger("store-agent.agent")


class AgentError(Exception):
    """Fatal agent problem (e.g. LLM unavailable) — safe message, no key leaked."""


# OpenAI tool schemas: the model sees these and decides which tool to call.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the store catalog by product name, id, "
                           "category or feature. Use for 'do you have...?' questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Free-text search, e.g. 'wool coat' or 'NW-JK-002'"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Check availability, price and sizes of one product "
                           "by its exact id like 'NW-SH-001'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_order",
            "description": "Look up an order by id like 'ORD-2024-001' and "
                           "return status, items and dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_return",
            "description": "Check whether a return is possible and get a summary "
                           "to show the customer BEFORE asking for confirmation. "
                           "Does not create anything.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "product_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "product_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_return_request",
            "description": "Create a return request. ONLY call this after the "
                           "customer has explicitly confirmed the summary with "
                           "'yes'/'confirm'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "product_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "confirmed": {"type": "boolean",
                                  "description": "True only after explicit customer confirmation"},
                },
                "required": ["order_id", "product_id", "reason", "confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search store policy documents (shipping, returns, "
                           "sizing). Use for policy questions like 'how long does "
                           "shipping take?' or 'what is the EU size for...?'",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
                "required": ["question"],
            },
        },
    },
]

TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}


class SupportAgent:
    """Stateful support agent: keeps a limited conversation history."""

    def __init__(self, client: Optional[Any] = None,
                 rag_instance: Optional[rag.StoreRAG] = None,
                 history: Optional[list[dict[str, Any]]] = None):
        self._client = client  # None -> llm.chat creates it lazily
        self._rag = rag_instance
        self.history: list[dict[str, Any]] = history if history is not None else []

    # -- history management ----------------------------------------------------
    def _messages_for_llm(self) -> list[dict[str, Any]]:
        """System prompt + last MAX_HISTORY_MESSAGES messages."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompts.build_system_prompt()}
        ]
        window = self.history[-config.MAX_HISTORY_MESSAGES:]
        messages.extend(window)
        return messages

    def reset(self) -> None:
        self.history.clear()

    # -- tool execution ----------------------------------------------------------
    def _execute_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run each requested tool and build assistant/tool messages in the
        EXACT order the OpenAI API requires."""
        # first the assistant message that contains the tool_calls
        assistant_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"],
                                 "arguments": call["arguments"]},
                }
                for call in tool_calls
            ],
        }
        results: list[dict[str, Any]] = [assistant_msg]

        for call in tool_calls:
            name = call.get("name", "")
            if name not in TOOL_NAMES:
                result = {"success": False, "error": f"Tool '{name}' is not allowed."}
            else:
                try:
                    arguments = json.loads(call.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        arguments = {}
                except json.JSONDecodeError:
                    arguments = {}
                if name == "search_policy":
                    # search_policy is served by the RAG layer, not tools.py
                    result = self._run_search_policy(
                        str(arguments.get("question", "")))
                else:
                    result = tools.run_tool(name, arguments)

            if name == "search_policy" and result.get("success"):
                payload = json.dumps(result, ensure_ascii=False)
                results.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": f"{prompts.TOOL_RESULT_GUARD}\n\n{payload}",
                })
            else:
                results.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })
            logger.debug("tool %s -> %s", name, json.dumps(result, ensure_ascii=False)[:300])

        return results

    def _run_search_policy(self, question: str) -> dict[str, Any]:
        if self._rag is None:
            self._rag = rag.StoreRAG()
        try:
            self._rag.ensure_index()
            return self._rag.query(question)
        except rag.RAGError as exc:
            return {"success": False, "error": str(exc)}

    # -- main entry point ----------------------------------------------------------
    def handle_user_message(self, user_text: str,
                            debug: bool = False) -> dict[str, Any]:
        """Process one customer message. Returns
        {"reply": str, "tool_rounds": int, "error": str|None}."""
        if not user_text or not user_text.strip():
            return {"reply": "", "tool_rounds": 0,
                    "error": "Empty message."}

        self.history.append({"role": "user", "content": user_text.strip()})

        reply_text: Optional[str] = None
        error_text: Optional[str] = None
        rounds = 0

        for _ in range(config.MAX_TOOL_ROUNDS):
            messages = self._messages_for_llm()
            try:
                response = llm.chat(messages, tools=TOOL_SCHEMAS, client=self._client)
            except llm.LLMError as exc:
                error_text = str(exc)
                break

            if response["finish_reason"] == "tool_calls" and response["tool_calls"]:
                rounds += 1
                tool_messages = self._execute_tool_calls(response["tool_calls"])
                self.history.extend(tool_messages)
                continue  # ask the model again with tool results included

            # normal answer
            reply_text = response.get("content") or ""
            break
        else:
            error_text = ("The assistant reached its tool-step limit. "
                          "Please rephrase your request.")

        if error_text is None and reply_text is None:
            error_text = "The assistant could not produce an answer."

        # keep only completed exchanges in history (drop tool chatter if error)
        if error_text is not None:
            self.history.append({
                "role": "assistant",
                "content": f"[system] {error_text}",
            })
            return {"reply": "", "tool_rounds": rounds, "error": error_text}

        self.history.append({"role": "assistant", "content": reply_text})
        return {"reply": reply_text, "tool_rounds": rounds, "error": None}


def trim_tool_history(history: list[dict[str, Any]],
                      keep: int = config.MAX_HISTORY_MESSAGES) -> list[dict[str, Any]]:
    """Trim history to the last `keep` messages WITHOUT breaking a
    tool_calls/tool message pair (assistant tool_calls must be followed by
    their tool results). Used before sending to the LLM."""
    if len(history) <= keep:
        return history
    trimmed = history[-keep:]
    # find the first message that starts a tool_call block and cut before it
    for i, message in enumerate(trimmed):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            # ensure every tool_call id has a matching tool message inside the window
            ids = {call["id"] for call in message["tool_calls"]}
            known = {m.get("tool_call_id") for m in trimmed[i + 1:]
                     if m.get("role") == "tool"}
            if not ids.issubset(known):
                return trimmed[:0] + history[len(history) - (keep + len(ids) + 1):]
    return trimmed
