"""Program entry point: terminal chat loop with the customer.

Run:
    python main.py          normal mode
    python main.py --debug  shows tool calls and config summary (no secrets)
"""
from __future__ import annotations

import logging
import sys

import agent
import config
import llm


def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_debug(message: str) -> None:
    print(f"  [debug] {message}")


def main() -> int:
    debug = "--debug" in sys.argv
    _setup_logging(debug)

    print("=" * 60)
    print("Northwind Outfitters - Customer Support Assistant")
    print("=" * 60)

    # 1) validate configuration (never prints the API key)
    try:
        config.validate()
    except config.ConfigError as exc:
        print(f"Configuration error:\n  {exc}")
        return 1
    if debug:
        _print_debug(config.masked_summary())

    # 2) create the LLM client (fails fast with a safe message)
    try:
        client = llm.create_client()
    except llm.LLMError as exc:
        print(f"LLM error:\n  {exc}")
        return 1

    # 3) build the agent
    support = agent.SupportAgent(client=client)

    print("\nType your message in English. Commands:")
    print("  /reset  - start a fresh conversation")
    print("  /exit   - quit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in ("/exit", "/quit"):
            print("Goodbye!")
            return 0
        if user_input.lower() == "/reset":
            support.reset()
            print("Conversation cleared.\n")
            continue

        result = support.handle_user_message(user_input, debug=debug)

        if result.get("error"):
            print(f"\nAssistant: Sorry, something went wrong: {result['error']}\n")
            continue

        print(f"\nAssistant: {result['reply']}\n")
        if debug:
            _print_debug(f"tool rounds used: {result['tool_rounds']}, "
                         f"history messages: {len(support.history)}")


if __name__ == "__main__":
    sys.exit(main())
