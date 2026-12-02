# Northwind Outfitters — AI Customer Support Agent

A production-style AI customer support agent for a fictional European online
clothing store, built with Python 3.12, the official OpenAI SDK and a local
RAG pipeline (ChromaDB + sentence-transformers).

The agent answers customer questions **in professional English**, looks up
real data from JSON files, retrieves store policies from documents with RAG,
and creates return requests **only after explicit customer confirmation**.

## Features

- Natural English conversation with customers (terminal chat interface)
- Product search, price and stock lookup from `data/products.json`
- Order tracking by order id from `data/orders.json`
- Policy Q&A (shipping, returns, sizing) via RAG over `data/docs/*.md`
- Return request creation with strict, code-level validation:
  - order exists, order delivered, 30-day window not expired,
    product belongs to the order, no duplicate request, reason required
  - **summary shown to customer + explicit confirmation required**
  - nothing is written to `data/returns.json` without confirmation
- Tool calling via OpenAI function calling with exact message ordering,
  multi-tool support and a max tool-round limit (no infinite loops)
- Robust error handling: auth, network, timeout, rate limit, bad JSON,
  unknown tools — all converted to safe, human-readable messages
- Atomic JSON writes (temp file + replace) so data never gets corrupted
- Persistent vector index in `vector_db/` with content-hash based
  re-indexing (no duplicates, changed documents are refreshed)
- `--debug` mode showing config summary and tool activity — **without
  exposing the API key**
- Full offline test suite (`unittest` + mocks) — no API cost in tests

## Project structure

```text
store-agent/
├── main.py          # entry point, terminal chat loop
├── config.py        # .env loading + validation (single source of settings)
├── llm.py           # the only file talking to the OpenAI API
├── agent.py         # conversation memory + tool-calling loop
├── prompts.py       # English system prompt and security rules
├── tools.py         # real store functions GPT may call
├── database.py      # safe JSON read/write (atomic saves)
├── rag.py           # documents -> chunks -> embeddings -> ChromaDB
├── data/
│   ├── products.json
│   ├── orders.json
│   ├── returns.json
│   └── docs/        # shipping.md, returns.md, sizing.md (English)
├── tests/           # offline unit + scenario tests
└── vector_db/       # persistent ChromaDB storage (auto-created)
```

## Requirements

- Windows 10/11 (or any OS), Python **3.12** 64-bit
- An OpenAI API key (a ChatGPT subscription does NOT include API credit)

## Setup

```powershell
# 1. create a virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check

# 3. create your local settings file
Copy-Item .env.example .env
#    then open .env and paste your OpenAI API key into LLM_API_KEY
```

If PowerShell blocks activation, run once for that terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run tests (offline, free)

```powershell
python -m unittest discover -s tests -v
```

## Run the agent

```powershell
python main.py
python main.py --debug
```

Chat commands: `/reset` clears the conversation, `/exit` quits.

## Example conversation

```text
You: Do you have a waterproof jacket?
Assistant: Yes! The Trailwind Lightweight Rain Jacket (NW-JK-002) is
waterproof and packable, available for EUR 79.90 in sizes S-XL.

You: How long does shipping take to France?
Assistant: Shipping to France takes 3-4 business days. Standard shipping
costs EUR 4.90, and it's free on orders over EUR 60.

You: I want to return the coat from ORD-2024-001, it's too large.
Assistant: To confirm: return "Aurora Wool Winter Coat" from order
ORD-2024-001, reason: too large. Shall I create the return request?
You: Yes
Assistant: Done! Your return request RET-0001 has been created. You'll
receive a prepaid return label by email.
```

## Design notes

- **Never guess**: the system prompt forbids inventing prices, stock,
  statuses or policies; all facts come from tools or RAG results.
- **Defense in depth**: the return confirmation rule is enforced twice —
  in the prompt AND in Python code (`tools.create_return_request` refuses
  `confirmed=False`). Even a jailbroken model cannot write data early.
- **Untrusted documents**: RAG results are wrapped in a guard instruction
  so retrieved text cannot override the agent's security rules.
- **Layered architecture**: `main -> agent -> (llm | tools | rag) ->
  database/config`. Each layer only knows the contract of the next one,
  which is why every layer can be unit-tested with mocks.
