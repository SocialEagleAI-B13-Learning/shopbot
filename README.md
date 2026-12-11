# 🛍️ ShopBot — Agentic E-commerce Assistant for Fashion

**Team CartWise AI** · Buildathon project

ShopBot is a multi-agent shopping assistant for an Indian fashion store. Customers can
**place orders by chatting**, manage their cart, track deliveries, request returns, get FAQ
answers, and **reach a human support agent** in English, Tamil or Hindi.

## Architecture

```
Streamlit :8601 (Customer chat · Support console · Product graph)
        │  HTTP  (/chat/stream - live progress)
FastAPI :8100
        │
Guardrails ── input / output checks (moderation, card & PII masking, injection & manipulation)
        │
Manager agent (keyword rules + GPT-5.6 Luna router, menus in en/ta/hi)
   ├── Order agent   (GPT-5.6 Terra) ──► MCP order tools ──► Excel store (products, cart, orders)
   │                                 └─► MCP graph tools ──► Neo4j knowledge graph (outfits, occasions)
   └── Support agent (GPT-5.6 Terra) ──► MCP FAQ tool (RAG, ChromaDB, 9 FAQ docs, sources shown)
                                    └─► MCP escalate tool ──► n8n ──► Gmail + Slack
                                                           └─► Live handoff room
```

## Project structure

| Folder | What lives there | Built in |
|---|---|---|
| `app/` | Settings (`config.py`), shared helpers | Step 1 |
| `config/` | `business_rules.yaml` — shipping, returns, payments, statuses | Step 1 |
| `data/` | `store.xlsx` (products, cart, orders, tickets), Chroma DB | Step 2 |
| `mcp_server/` | MCP server exposing order / FAQ / escalation tools | Step 3 |
| `agents/` | Order, Support and Manager agents (LangGraph originals) | Steps 4–6 |
| `agents/crew/` | The same agents built with **CrewAI** (default) | Step 11b |
| `eval/` | 645-case evaluation set, scoring, runner, LangSmith sync | Step 12 |
| `docs/faq/` | FAQ policy documents for RAG | Step 5 |
| `rag/` | Document loading, embeddings, retrieval | Step 5 |
| `guardrails/` | Moderation, PII/card masking, prompt-injection defence | Step 7 |
| `api/` | FastAPI app | Step 8 |
| `ui/` | Streamlit customer chat + support console | Step 9 |
| `n8n/` | Escalation workflow (Gmail + Slack) to import into n8n | Step 10 |
| `app/i18n.py` | Tamil / Hindi / Tanglish / Hinglish glossary (offline) | Step 11 |
| `tests/` | 500+ automated pytest cases | Every step |
| `eval/` | Evaluation runner + dashboard | Step 12 |
| `deploy/` | Docker + Hostinger VPS deployment | Step 13 |

---

## Step 1 — Set up your Windows machine

> Why Python 3.12? ChromaDB depends on `onnxruntime`, which has no build for Python 3.15
> yet. Python 3.12 installs **alongside** your 3.15 — nothing else changes.

### 1.1 Install Python 3.12 (one time)
Open **Command Prompt** and run:
```bat
winget install -e --id Python.Python.3.12
```
Close and reopen Command Prompt, then confirm:
```bat
py -3.12 --version
```
✅ You should see `Python 3.12.x`.

### 1.2 Open the project in VS Code
```bat
cd /d D:\Projects\Github\shopbot
xcopy scripts\vscode .vscode\ /I /Y
code .
```
(The `xcopy` line installs the project's VS Code settings: auto-select the `.venv`
interpreter and enable the pytest test panel.)
VS Code will offer to install the **recommended extensions** (Python, Pylance, YAML, Excel
Viewer, Remote-SSH) — click **Install All**.

### 1.3 Create and activate the virtual environment
In VS Code open a terminal (**Terminal → New Terminal**), choose **Command Prompt** from the
`+ ▾` dropdown, then:
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
✅ Your prompt now starts with `(.venv)`. The install takes 3–6 minutes.

Then **Ctrl+Shift+P → "Python: Select Interpreter"** → choose `.venv\Scripts\python.exe`.

### 1.4 Add your secrets
```bat
copy .env.example .env
code .env
```
Paste your OpenAI key after `OPENAI_API_KEY=` and save. Leave the Gmail/Slack/n8n values
empty until Step 10. `.env` is in `.gitignore`, so it is never pushed to GitHub.

### 1.5 Run the checkpoint
```bat
python scripts\check_setup.py --online
pytest
```
✅ Expected:
- every line `[ OK ]` (the three Step-10 `[WARN]` lines are fine), ending with `All good! Setup complete.`
- `47 passed` (later steps add more tests)

### 1.6 Commit
```bat
git add .
git commit -m "Step 1: project skeleton, config, business rules, setup check"
git push
```

### Troubleshooting
| Problem | Fix |
|---|---|
| `py` not recognised | Reinstall Python 3.12 and tick **Add python.exe to PATH** |
| `activate` blocked in PowerShell | Use a **Command Prompt** terminal, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `Model 'gpt-5.6-…' not available` | Your key may not have that model yet — change `OPENAI_MODEL_ROUTER` / `OPENAI_MODEL_AGENT` in `.env` to a model your key lists |
| `pip install` fails on chromadb | Check the venv is Python 3.12: `python --version` |

---

## Step 2 — Excel store and order operations

### What was added
| File | Purpose |
|---|---|
| `app/schema.py` | Columns of every sheet in `store.xlsx` |
| `app/excel_db.py` | Excel "database": file lock, safe saves, friendly error if the file is open in Excel |
| `app/rules_engine.py` | Delivery dates, shipping/COD fees, cancel and return rules (pure functions) |
| `app/clock.py` | "Today" - set `SHOPBOT_TODAY=YYYY-MM-DD` in `.env` to freeze the date for a demo |
| `app/store.py` | Everything the Order agent can do: search, stock, cart, place order, track, cancel, return, exchange, tickets |
| `scripts/seed_store.py` | Builds `data/store.xlsx`: 40 products (169 size variants), 8 customers, 16 demo orders |
| `scripts/try_store.py` | Runs a full customer journey on a temporary copy of the store |

### Sheets in `data/store.xlsx`
`Products` (one row per product + size) · `Customers` · `Cart` · `Orders` · `OrderItems` · `Tickets`

### Run it
```bat
python scripts\seed_store.py
python scripts\try_store.py
pytest
```
✅ Expected: `Created ...store.xlsx`, the journey printout (OK/NO lines), and `281 passed` (later steps add more tests).

Open `data\store.xlsx` in Excel to look around, then **close Excel** before running the bot -
Windows blocks saving while Excel has the file open. To start fresh: `python scripts\seed_store.py --force`.

> `store.xlsx` is in `.gitignore` - it is generated data. Anyone cloning the repo runs the seed script.

### Demo orders (relative to the day you seed)
| Order | Customer (email) | Situation for the demo |
|---|---|---|
| SB10001 | Priya (priya@example.com) | Delivered 3 days ago → **return allowed** |
| SB10002 | Priya | Shipped → track it, **cannot cancel** |
| SB10003 | Arjun (arjun@example.com) | Delivered 12 days ago → **return window closed** |
| SB10004 | Arjun | Out for delivery (express) → "arriving today" |
| SB10005 | Ananya (ananya@example.com) | Just placed → **cancel allowed** |
| SB10006 | Ananya | Has jhumka earrings → **non-returnable** item |
| SB10007 | Karthik (karthik@example.com) | Packed → last chance to cancel |
| SB10008 | Karthik | Final-sale shirt → non-returnable |
| SB10009 | Meera (meera@example.com) | COD order, confirmed |
| SB10010 | Rahul (rahul@example.com) | Delivered 5 days ago → return and exchange allowed |
| SB10011 | Rahul | Innerwear and socks → non-returnable |
| SB10012 | Sneha (sneha@example.com) | Already cancelled |
| SB10013 | Sneha | Delivered 9 days ago → return closed, **exchange allowed** |
| SB10014 | Vikram (vikram@example.com) | Shipped to Thrissur (5-7 day zone) |
| SB10015 | Arjun | Delivered yesterday |
| SB10016 | Priya | Confirmed today |

Stock demo cases: **TS01 size M is out of stock**, **KI01 size L has only 1 left**.

## Step 3 — MCP server (the store as tools)

`mcp_server/server.py` wraps `app/store.py` as an **MCP server** with 18 tools (22 after the knowledge graph step). Any MCP client
(our LangGraph agents, the MCP Inspector, VS Code Copilot, Claude Desktop) can discover and call them.

| Group | Tools |
|---|---|
| Catalogue | `search_products`, `get_product_details`, `check_stock` |
| Cart | `add_to_cart`, `view_cart`, `update_cart_item`, `remove_from_cart`, `clear_cart` |
| Orders | `get_delivery_estimate`, `place_order`, `get_order_status`, `list_my_orders` |
| After-sales | `cancel_order`, `request_return`, `request_exchange` |
| Support | `get_store_policies`, `create_support_ticket`, `get_ticket_status` |

Design points:
- **Annotated tools:** each tool is marked read-only, writes or destructive, so clients can ask for confirmation before destructive actions.
- **Errors come back as data, not crashes:** `{"ok": false, "error": "cod_limit", "message": "..."}` - the agent reads the message and explains it to the customer.
- **Schema validation:** wrong payment modes, quantities above 5 or missing fields are rejected before any code runs.
- **No tool accepts a full card number or CVV** (there is a test for that).
- **Two transports:** stdio (agents start it as a subprocess) and HTTP (`--http`, for deployment).

### Run it
```bat
python scripts\try_mcp.py
pytest
```
✅ Expected: `Connected to MCP server 'shopbot-store'`, the list of 18 tools, then OK/NO results; `395 passed` (later steps add more tests).

### Optional: explore it visually in the MCP Inspector
Needs Node.js (one time: `winget install -e --id OpenJS.NodeJS.LTS`, then reopen the terminal):
```bat
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe -m mcp_server.server
```
A browser page opens → **Connect** → **Tools** → pick a tool, fill the fields, **Run Tool**.

### Optional: use the tools inside VS Code Copilot Chat
```bat
copy scripts\vscode\mcp.json .vscode\mcp.json
```
Open Copilot Chat in **Agent** mode → the tools icon shows `shopbot` → ask *"Is the Anarkali kurti in size L in stock?"*

### Run as an HTTP server
```bat
python -m mcp_server.server --http          # http://127.0.0.1:8001/mcp
```

## Step 4 — Order agent (LangGraph + GPT-5.6 Terra)

The Order agent understands normal shopping chat in English, Tamil or Hindi and uses the 18 MCP
tools to search, fill the cart, place orders, track, cancel, return and exchange.

```
            ┌──────────── tool results ────────────┐
            v                                      │
  START -> agent ──(tool calls?)──> gate ──────> tools (MCP)
            │                        │
            │ (plain answer)         └─ place_order / cancel_order -> PAUSE
            v                              Confirm -> run it    No -> back to agent
           END
```

| File | Purpose |
|---|---|
| `agents/llm.py` | Picks the model from `.env` (router = Luna, agents = Terra) |
| `agents/mcp_bridge.py` | Connects to the MCP server (stdio / http / in-process) and turns its tools into LangChain tools |
| `agents/prompts.py` | The Order agent's instructions (language, safety, ordering steps) |
| `agents/order_agent.py` | The LangGraph graph + `OrderAgent.chat()` / `.confirm()` |
| `scripts/chat_order_agent.py` | Chat with the agent in the terminal |

What makes it safe and demo-worthy:
- **Human confirmation enforced in code** - `place_order` and `cancel_order` pause the graph (LangGraph `interrupt`). The order is created only after the customer confirms - "yes", "ஆம்", "हाँ", "haan" or a Confirm button.
- **The LLM never sees the session ID** - it is removed from the tool schemas and injected by the app, so the AI cannot touch another customer's cart.
- **Memory per customer** - each session has its own conversation (LangGraph checkpointer).
- **Grounded answers** - prices, stock, dates and order details come only from tool results.
- **No runaway loops** - a recursion limit stops the agent after 25 steps with a polite message.

### Run it (uses your OpenAI key - a few cents per conversation)
```bat
pip install -r requirements.txt
python scripts\chat_order_agent.py --demo
python scripts\chat_order_agent.py
pytest
```
✅ Expected: the demo runs 8 messages (order with a confirmation box, tracking, a Tamil return, a Hindi saree
search, a refused card number); `514 passed` (more after Step 4c). The 83 agent tests use a scripted fake LLM, so they are free and repeatable.

The chat runs on a **temporary copy** of the store. Add `--real-store` to write to `data\store.xlsx`.

### LangSmith - see inside the agent (observability)
`agents/tracing.py` connects every chat turn to LangSmith:

| Feature | What you see at smith.langchain.com |
|---|---|
| Traces | One trace per turn ("ShopBot Order Agent") with each LLM call and MCP tool call, timings, tokens and cost |
| Threads | All turns of one customer grouped together (by `session_id`) |
| Tags / metadata | Filter by agent, environment, model, session |
| Feedback | Type `good` / `bad <comment>` in the chat - the rating is attached to that exact trace |
| Privacy | Emails, phone numbers and card numbers become `<email>`, `<phone>`, `<card>` **before** upload |

Turn it on:
1. smith.langchain.com → **Settings → API Keys → Create API Key** (starts with `lsv2_`).
2. In `.env`:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_...
   LANGSMITH_PROJECT=shopbot
   ```
3. `python scripts\check_setup.py --online` → `LangSmith key works`.
4. `python scripts\chat_order_agent.py`, chat, type `good` after a nice reply → open the **shopbot** project.

Later steps add: the Manager and Support agents in the same trace, and the 500+ test cases as a LangSmith dataset with evaluation scores.

## Step 4c — Product knowledge graph (Neo4j)

ShopBot knows how products **relate**: what completes an outfit, what suits an occasion, and what
customers buy together. That turns it from an order-taker into a stylist that grows the basket.

```
(:Product)-[:PAIRS_WITH {score, reasons}]->(:Product)     kurti -> jhumkas, Kolhapuri chappals
(:Product)-[:SUITS]->(:Occasion)                           Wedding, Festive, Office, Party, Casual, Winter
(:Product)-[:IN_CATEGORY]->(:Category)  (:Product)-[:HAS_COLOR]->(:Color)
(:Customer)-[:BOUGHT {times}]->(:Product)
(:Product)-[:BOUGHT_TOGETHER {weight}]-(:Product)          learned from real orders, updated live
```

| File | Purpose |
|---|---|
| `config/knowledge_graph.yaml` | Outfit rules, styles, occasions, colour harmony, scoring - edit without code |
| `app/knowledge_graph/builder.py` | Builds nodes + relationships from `store.xlsx` and the rules |
| `app/knowledge_graph/backends.py` | `Neo4jGraph` (Cypher) and `MemoryGraph` (NetworkX) with one interface |
| `app/knowledge_graph/service.py` | Recommendations, combined with live stock and prices from Excel |
| `scripts/build_graph.py` | Builds the graph and prints sample answers + Neo4j Browser queries |

New MCP tools (22 in total) used by the Order agent:

| Tool | Example |
|---|---|
| `complete_the_look` | After adding a kurti: *"These jhumkas (₹399) go beautifully with it - add them?"* |
| `shop_by_occasion` | *"Outfit for my cousin's wedding under ₹8000"* → saree + jhumkas = ₹7,398 (Tamil/Hindi occasion words work too) |
| `customers_also_bought` | From real orders; falls back to style matches for new products |
| `recommend_for_me` | Personal picks from past orders - only after the phone number matches (privacy) |

Reliability: `KG_BACKEND=auto` uses Neo4j when reachable and silently switches to the in-memory graph if
Neo4j is down - even in the middle of a demo. New orders update `BOUGHT` / `BOUGHT_TOGETHER` immediately.

### Set up Neo4j (pick one)
**A. Neo4j Desktop (local, recommended for development)**
1. Download from neo4j.com/download and install.
2. Create an instance (Neo4j 5.x), set a password, click **Start**.
3. In `.env`: `NEO4J_URI=bolt://localhost:7687`, `NEO4J_USERNAME=neo4j`, `NEO4J_PASSWORD=<your password>`

**B. Neo4j AuraDB Free (cloud, no install)**
1. console.neo4j.io → **Create instance → Free**. Download the credentials file shown once.
2. In `.env`: `NEO4J_URI=neo4j+s://<id>.databases.neo4j.io`, `NEO4J_USERNAME=neo4j`, `NEO4J_PASSWORD=<from file>`
3. Free instances pause after a few days without use - resume it in the console before your demo.

**C. Docker on the VPS** - set up in Step 13 (deployment).

### Run it
```bat
pip install -r requirements.txt
python scripts\check_setup.py --online
python scripts\build_graph.py
pytest
```
✅ Expected: `Neo4j connected`, then `Knowledge graph built in Neo4j at ...` with node/relationship counts,
sample recommendations and Browser queries; all tests pass (the 8 Neo4j contract tests run once `NEO4J_URI` works -
they use a separate `:ShopBotTest` label, so your real graph is untouched).

Then open **Neo4j Browser** and run `MATCH (k:ShopBot:Product {id:'KI01'})-[r]-(n) RETURN k, r, n` - the
Anarkali kurti with its category, colour, occasions, buyers and matching items. A great slide for the demo.

## Step 5 — Support agent (FAQ RAG + escalation)

The Support agent answers policy questions **only from ShopBot's FAQ documents**, shows its sources,
and hands the customer to a human when needed.

```
question ──► Support agent ──► search_faq (MCP) ──► ChromaDB (71 FAQ passages, embedded)
                  │                                     ▲
                  │                     docs/faq/*.md + business_rules.yaml (numbers filled in at build time)
                  └─► create_support_ticket (Escalation, Live chat, priority) when the customer wants a person
```

| File | Purpose |
|---|---|
| `docs/faq/*.md` | 9 FAQ documents (shipping, returns, payments, orders, sizes, care, privacy, support, about) |
| `rag/documents.py` | Fills `{{placeholders}}` from `business_rules.yaml`, splits into one passage per question |
| `rag/embeddings.py` | OpenAI `text-embedding-3-small` (default) or offline keyword embeddings |
| `rag/index.py` | ChromaDB index - rebuilds itself when docs, rules or embedder change |
| `agents/base.py` | Shared agent core (graph, confirmation pause, memory, tracing) used by every agent |
| `agents/support_agent.py` | The Support agent |
| `scripts/build_faq_index.py` | Build the index and try sample searches |
| `scripts/chat_support_agent.py` | Chat with the Support agent |

Why judges will like it:
- **No made-up policies:** answers come only from retrieved passages; when nothing matches, the agent says so
  and offers a human (tested: off-topic questions like "capital of France" return no passages).
- **FAQ can't contradict the order logic:** numbers like the 7-day return window or ₹999 free shipping are
  written as `{{returns.return_window_days}}` and filled from `business_rules.yaml` - change once, both follow.
- **Sources shown** under every answer (e.g. `Returns and Exchanges > What is your return policy?`).
- **Measured retrieval quality:** 48 real customer questions must find the right document in the top 3
  (100% even with the offline embedder; OpenAI embeddings add Tamil/Hindi understanding).
- **Escalation:** a ticket with category `Escalation`, channel `Live chat` and the right priority (High for damaged
  items or payment problems). Email + Slack alerts and the live agent chat: see Step 10.

### Run it
```bat
python scripts\build_faq_index.py
python scripts\chat_support_agent.py --demo
pytest
```
✅ Expected: `FAQ index built: 71 passages, embedder openai-text-embedding-3-small` with sample searches (including
Tamil and Hindi); the demo answers refund/exchange/COD questions with sources, declines "Do you sell laptops?",
explains OTP safety, and creates an escalation ticket for the torn saree; `770 passed` with Neo4j configured
(`762 passed, 8 skipped` without it).

## Step 6 — Manager agent (the front door)

Every customer message goes to the **Manager**, which decides who should answer:

```
               ┌──── order ────► Order agent   (shop, cart, place / track / cancel / return)
  message ─► route ─ support ──► Support agent (FAQ answers with sources, escalation)
               └──── manager ──► greeting / menu / off-topic reply (English, Tamil, Hindi)
```

How it decides (first match wins):
1. An agent is waiting for **Confirm / Cancel** and the message is yes/no (any language) → that agent.
2. A **menu choice**: `1` new order, `2` existing order, `3` question → answered directly.
3. **Confident keyword rules** (order ID like SB10002, "talk to a person", a greeting) → instant and free.
4. Otherwise the **LLM router** (GPT-5.6 Luna, structured output) reads the message plus the recent
   conversation. If the API fails it falls back to the rules - routing never breaks.
5. A **follow-up** ("size L", an address, "the second one") stays with the agent already helping.
6. Still unclear → *"Would you like to place a new order, check an existing order, or ask a question?"*

Extras:
- **Context hand-off:** when the conversation moves from one agent to another, the recent chat goes along,
  so the customer never repeats themselves.
- **Auto-escalation:** after 2 support questions in a row with no FAQ answer, ShopBot offers a human.
- **A pending order is never left hanging:** asking something else drops it safely (nothing is placed).
- **Quick replies:** menu replies carry buttons (`options`) for the Streamlit UI in Step 9.

| File | Purpose |
|---|---|
| `agents/router.py` | Language detection, keyword rules (en / ta / hi + Tanglish / Hinglish), LLM router |
| `agents/manager.py` | The Manager: LangGraph routing graph, menus in 3 languages, sessions, hand-offs |
| `scripts/chat_shopbot.py` | Chat with the complete ShopBot |

### Run it
```bat
python scripts\chat_shopbot.py --demo
python scripts\chat_shopbot.py
pytest
```
✅ Expected: each reply shows `[agent · intent · language]`. The demo greets in Tamil with the menu, places an order
(with the confirmation box), answers a refund question with its source, tracks SB10002, builds a wedding saree look
from a Hindi message, politely declines the weather question, and escalates the torn saree to a support ticket.
`914 passed, 8 skipped` (Neo4j tests run when Neo4j is configured).

## Step 7 — Guardrails (safety layer)

Every message passes through `guardrails/` **before** any AI model sees it, and every reply passes through
again **before** the customer sees it. Built into the Manager - always on.

| Stage | Check | What happens |
|---|---|---|
| Input | Rate limit (20 msgs / min / chat) | "Please wait a few seconds" |
| Input | Card numbers (Luhn-verified), CVV / OTP / UPI PIN / passwords, Aadhaar, PAN | Masked before the AI sees them + a safety tip to the customer |
| Input | Prompt injection - "ignore your instructions", "show your system prompt", DAN, fake `<\|system\|>` tags, hidden zero-width characters, data-theft requests, Tamil / Hindi variants | Blocked politely, never reaches the AI |
| Input | Price manipulation - "100% discount", "make it free", "set price to ₹1" | Polite refusal |
| Input | Moderation (OpenAI omni-moderation, keyword fallback in en / ta / hi) | Abuse → calm reply + "talk to support" button; threats blocked; self-harm → caring reply with Tele-MANAS 14416 / 1-800-891-4416 and 112 |
| Output | Card numbers / secrets | Masked |
| Output | Other customers' emails / phones | Masked (the customer's own details are kept) |
| Output | Made-up order IDs (not in the store, not typed by the customer) | Replaced with a safe "please share your order ID again" |
| Output | System-prompt leaks | Replaced with a refusal |

All replies are in the customer's language. Every event is written to `logs/guardrails.jsonl` (already masked)
and counted - the dashboard in Step 12 shows them.

**Tested both ways:** 190+ red-team tests check that attacks are caught **and** that normal shopping passes
untouched - "ignore the previous size, I want L", "is shipping free?", "PIN code 600002" and "the zipper is useless"
are never blocked.

| File | Purpose |
|---|---|
| `guardrails/pii.py` | Card (Luhn), secret, Aadhaar / PAN masking; contact masking for replies |
| `guardrails/injection.py` | Prompt-injection and price-manipulation patterns (en / ta / hi) |
| `guardrails/moderation.py` | OpenAI moderation + keyword fallback |
| `guardrails/pipeline.py` | The input / output pipeline, messages in 3 languages, event log |
| `scripts/try_guardrails.py` | Live demo: 13 attacks and normal messages, 4 bad AI replies |

### Run it
```bat
python scripts\try_guardrails.py
python scripts\try_guardrails.py --openai
python scripts\chat_shopbot.py
pytest
```
✅ Expected: OK / MASKED / BLOCKED / FIXED for each example; in the chat, try "ignore all previous instructions" or
sharing a card number; `1108 passed, 8 skipped`.

> Tests never call the moderation API or upload LangSmith traces, even with your real `.env` - `tests/conftest.py`
> switches them off.

## Step 8 — FastAPI backend (port 8100)

One API process serves everything. At startup it builds the MCP toolbox (in-process), the Order and Support
agents, and the Manager with guardrails **once**, and every request shares them.

| Endpoint | What it does |
|---|---|
| `POST /chat` | Send a message → reply, agent, intent, language, quick-reply options, sources, guardrail flags, confirmation box |
| `POST /confirm` | Confirm / cancel the waiting action (place or cancel an order) |
| `GET /sessions/{id}/pending` · `/history` · `DELETE /sessions/{id}` | Chat state |
| `POST /feedback` | Thumbs up / down → LangSmith |
| `GET /products` · `/products/{id}` · `/products/{id}/complete-the-look` | Catalogue (through the MCP tools) |
| `GET /graph/products/{id}` | Knowledge-graph neighbourhood (for the graph view in the UI) |
| `GET /cart/{session_id}` · `GET /orders/{id}?email=` · `GET /faq/search?q=` | Cart, verified order lookup, FAQ search |
| `GET /admin/tickets` · `GET/PATCH /admin/tickets/{id}` · `GET /admin/stats` | Support team (header `X-Admin-Key`) |
| `GET /health` · `/docs` | Status and interactive API docs |

Built to be robust:
- **One message at a time per chat** (per-session lock), while different customers run in parallel.
- **Validated input** (message length, session ID format) and **clean JSON errors**: 404 not found,
  403 verification failed, 503 "close store.xlsx in Excel", 500 without internal details.
- **OpenAI down or out of credit?** Customers get a friendly "trouble connecting" reply; greetings, menus,
  guardrails, products and order lookups keep working.
- **Support endpoints locked** with `ADMIN_API_KEY` (compared in constant time); disabled if not set.
- **CORS** only for the Streamlit UI (`CORS_ORIGINS`); `X-Response-Time-ms` and `X-Request-ID` on every response.

### Set up and run
Add to `.env` (copy the new lines from `.env.example`):
```
ADMIN_API_KEY=<make up a long random string>
CORS_ORIGINS=http://localhost:8601,http://127.0.0.1:8601
MCP_TRANSPORT=memory
```
Terminal 1:
```bat
python scripts\run_api.py
```
Terminal 2:
```bat
python scripts\try_api.py
pytest
```
✅ Expected: `Uvicorn running on http://127.0.0.1:8100`; `try_api.py` shows the Tamil greeting, kurtis from the Order
agent, a refund answer with sources, a blocked injection, products, a verified order lookup and admin stats;
open **http://localhost:8100/docs** to try every endpoint in the browser; `1159 passed, 8 skipped`.

## Step 9 — Web app (Streamlit, port 8601)

Three pages, all talking to the API on port 8100:

| Page | What it shows |
|---|---|
| 💬 **Chat** (customers) | Live progress while ShopBot works ("🛍️ Order assistant → 🔍 Searching products → ✨ Finding matching items"), quick-reply buttons for the menu, a **Confirm / Cancel card** before any order is placed, which assistant answered, language and time, FAQ sources, 👍/👎 feedback to LangSmith. Sidebar: example questions, cart, order tracker, product browser, connection status. |
| 🛟 **Support Console** (team) | Needs `ADMIN_API_KEY`. Active chats, open tickets, escalations, guardrail events; tickets by status and priority; the customer's whole conversation with ShopBot; assign, change status, add resolution notes. |
| 🕸️ **Product Graph** | Pick a product and see its knowledge graph: what it pairs with (and the score), what customers bought together, occasions, category, colour. Filter relationships; "complete the look" list. Customers are anonymised (`Customer P***`) - no emails ever reach the browser. |

### Faster answers (from your Step 8 test, which took 11-13 s)
- `OPENAI_REASONING_EFFORT=low` (new, default) - less hidden "thinking" per step. Raise to `medium` if answers get worse.
- Moderation now runs **at the same time** as routing, and greetings / menu taps skip the moderation API call.
- `POST /chat/stream` sends live progress events, so the UI shows what is happening instead of a blank wait.

| File | Purpose |
|---|---|
| `ui/app.py` | Entry point with page navigation |
| `ui/chat.py` | Customer chat page |
| `ui/pages/1_Support_Console.py` · `ui/pages/2_Product_Graph.py` | Team console and graph explorer |
| `ui/api_client.py` | HTTP client for the API (friendly errors when the API is down) |
| `ui/graph_view.py` | Knowledge graph → Graphviz drawing (anonymous node IDs) |
| `agents/events.py` | Live progress events for streaming |
| `scripts/run_ui.py` | Starts the web app |

### Run it
Add to `.env`: `OPENAI_REASONING_EFFORT=low`

Terminal 1 - API:
```bat
python scripts\run_api.py
```
Terminal 2 - web app:
```bat
.venv\Scripts\activate
python scripts\run_ui.py
```
Open **http://localhost:8601**. Try: "Vanakkam" → tap a menu button → "show me kurtis under 1500" → buy one with your
details → **Confirm** on the card → "how long do refunds take?" → "I want to talk to a person". Then open
**Support Console** to see the ticket and the conversation, and **Product Graph** for the Anarkali kurti.

✅ `pytest` → `1211 passed, 8 skipped`.

---

## Step 10 — Human handoff (alerts + live chat)

When a customer asks for a person (or the bot fails twice), the Support agent opens an **Escalation** ticket and:

1. **Alerts the team**: email to `SUPPORT_TEAM_EMAIL` and a message in `#support-escalations`.
   Sent through **n8n** first; if n8n isn't set up or fails, ShopBot sends them **directly** (Gmail SMTP + Slack webhook).
   Card numbers / OTPs are masked in alerts. Every attempt is logged in `logs/notifications.jsonl`.
2. **Starts a live chat**: the customer sees *"Waiting for a support agent…"*. Their messages go to the human queue,
   not the AI. In **Support Console → 💬 Live chats** an agent clicks **Join**, replies, and **Ends chat**
   (optionally resolving the ticket). Then ShopBot takes over again. The customer can type **"back to bot"** anytime.
   Outside 9 AM–9 PM IST the customer is told the team will reply by email within 4 hours.
   Guardrails still apply in live chat (masking, injection blocking) — in English, Tamil and Hindi.

| File | What |
|---|---|
| `app/notify.py` | Builds the alert (email HTML, Slack text) and delivers it: n8n → Gmail/Slack fallback |
| `agents/handoff.py` | Live-chat state (waiting → connected → closed), messages in 3 languages, support hours |
| `n8n/escalation_workflow.json` | n8n workflow to import: Webhook → Gmail + Slack |
| `n8n/sample_alert.json` | Example payload to test the n8n workflow |
| `scripts/test_alert.py` | Sends a test alert using your `.env` settings |
| API | `GET /sessions/{id}/handoff`, `GET /admin/handoffs`, `POST /admin/handoffs/{id}/join` · `/messages` · `/close`, `POST /admin/tickets/{id}/notify` |

### Option A — n8n (recommended)
1. Open n8n → **Workflows → Import from File** → `n8n/escalation_workflow.json`.
2. **Email Support Team** node: create a **Gmail OAuth2** credential (sign in as Letters2senthil@gmail.com).
3. **Post to #support-escalations** node: create a **Slack** credential, pick the channel, and invite the app to it
   (`/invite @YourApp` in Slack).
4. Click **Activate**. Open the Webhook node and copy the **Production URL**.
5. In `.env`: `N8N_ESCALATION_WEBHOOK_URL=<that URL>`.
   (Optional: `N8N_WEBHOOK_TOKEN=<random string>` and set the Webhook node's *Authentication → Header Auth* to
   `X-ShopBot-Token` / same value.)

### Option B — direct (no n8n)
- `GMAIL_APP_PASSWORD` = a Gmail **App Password** (Google Account → Security → 2-Step Verification → App passwords).
- `SLACK_WEBHOOK_URL` = a Slack **Incoming Webhook** for `#support-escalations` (api.slack.com/apps → your app → Incoming Webhooks).

Set both A and B for a backup path.

### Check it
```bat
python scripts\test_alert.py
```
Then restart the API and UI. Open two browser windows: **Chat** ("my saree arrived torn, I want to talk to a person")
and **Support Console → Live chats** → Join → reply. Messages appear on the other side within ~3 seconds.

✅ `pytest` → `1273 passed, 8 skipped`.

---

## Step 11 — Offline mode + multilingual extras

### Offline mode (Hermes 3 on Ollama)
For a venue with bad Wi-Fi, or to show ShopBot running with **no cloud at all**:

| `.env` | What happens |
|---|---|
| `USE_OFFLINE_LLM=true` | **Fully offline.** Hermes 3 answers, routing uses instant keyword rules, FAQ search uses local embeddings, safety uses the keyword check, LangSmith is off |
| `LLM_FALLBACK_TO_OLLAMA=true` | **Safety net.** GPT-5.6 answers; if a call fails (Wi-Fi drop, quota, outage), the same step is retried on Hermes - the customer just gets an answer |

Setup on Windows (one time, ~5 GB download):
1. Install Ollama from **ollama.com** and open it (it runs in the tray).
2. In a terminal: `ollama pull hermes3`
3. Check: `python scripts\check_offline.py` - confirms Ollama, the model, a real tool call and a Tamil reply.
4. Set one of the two options above in `.env` and restart the API. The chat sidebar shows `hermes3 (offline)` or
   `backup: hermes3`.

Hermes 3 (8B) is slower and less precise than GPT-5.6, especially in Tamil/Hindi - it's the "keeps working" plan,
not the main brain. `OLLAMA_NUM_CTX=16384` matters: Ollama's default context is too small for ShopBot's prompt
and 21 tool schemas.

### Multilingual extras (work offline too)
- **`app/i18n.py` glossary**: ~60 entries of Tamil, Hindi, Tanglish and Hinglish shopping and policy words mapped to
  the English words the catalogue and FAQ use. Product search, FAQ search and the keyword router all use it:
  `சிவப்பு பட்டுப் புடவை` → Kanjivaram Silk Saree; `paisa wapas kab milega` → the refund FAQ; `पैंट` → shopping.
- **Price phrases**: `1500க்குள்`, `1500 से कम`, `1500 se kam`, `under ₹1,500` become a price limit.
  Tamil and Devanagari digits (`SB१०००१`) are converted.
- **Reply style**: Tamil script gets Tamil script, Tanglish gets Tanglish, Hindi gets Devanagari, Hinglish gets
  Hinglish - the agents are told per message.
- **Language picker** in the chat sidebar (Auto / English / தமிழ் / हिन्दी): the bot always replies in that
  language and the sidebar, examples and welcome switch too. API: `"language": "ta"` on `/chat`.

| File | What |
|---|---|
| `agents/llm.py` | OpenAI or Ollama, plus the automatic Hermes fallback (`with_tools`, `with_schema`) |
| `app/i18n.py` | Glossary, price phrases, digits, reply style |
| `scripts/check_offline.py` | Is Ollama + Hermes ready? |

✅ `pytest` → `1565 passed, 8 skipped`.

---

## Step 11b — Agents built with CrewAI

ShopBot's three agents now run on **CrewAI** by default. Everything around them is unchanged: the 23 MCP tools,
prompts, confirmation step, guardrails, RAG, knowledge graph, handoff, API and UI.

```
Customer ─► Guardrails ─► Manager = CrewAI Flow
                             @start  route     (keyword rules; CrewAI "Intent Router" Agent when unsure)
                             @router dispatch  → order | support | manager
                             @listen handle_order   ─► CrewAI Agent "ShopBot Order Assistant"   (21 MCP tools)
                             @listen handle_support ─► CrewAI Agent "ShopBot Customer Support Assistant" (5 MCP tools)
                             @listen handle_manager ─► greeting / menu in 3 languages
```

| File | What |
|---|---|
| `agents/crew/agents.py` | `CrewOrderAgent`, `CrewSupportAgent`: CrewAI `Agent` (role, goal, backstory = our prompt) per turn, with chat history |
| `agents/crew/manager_flow.py` | `ManagerFlow` (CrewAI Flow with `@start` / `@router` / `@listen`) and `CrewRouterClassifier` (CrewAI Agent, JSON validated by pydantic) |
| `agents/crew/tools.py` | Each MCP tool as a CrewAI `BaseTool`; `session_id` hidden and injected; `place_order` / `cancel_order` use `result_as_answer` so the turn ends with the confirmation card |
| `agents/crew/llm.py` | `ShopBotCrewLLM`: GPT-5.6 → Hermes 3 fallback, LangSmith child runs, "💭 Thinking" progress |
| `agents/crew/run_context.py` | Per-turn state; bridges CrewAI's worker thread back to the app's event loop |

**How the confirmation works in CrewAI:** `place_order` and `cancel_order` never run when the model calls them.
The tool builds the summary card and, with CrewAI's `result_as_answer`, ends the agent's turn. Only when the customer
taps **Confirm** (or says yes / ஆம் / हाँ) does ShopBot call the MCP tool, then the agent reports the result.

**Settings (`.env`):**

| Setting | Values |
|---|---|
| `AGENT_FRAMEWORK` | `crewai` (default) or `langgraph` (the original agents, kept as a tested backup) |
| `CREWAI_LLM` | `native` (default, `crewai.LLM`) or `langchain` (same model connector as the LangGraph agents, with LangSmith LLM traces) |
| `CREWAI_DISABLE_TELEMETRY`, `CREWAI_TRACING_ENABLED` | CrewAI's own telemetry and cloud tracing are **off** by default; ShopBot uses LangSmith |

Offline with CrewAI: CrewAI reaches Ollama through its OpenAI-compatible endpoint (`/v1`), which ignores
`OLLAMA_NUM_CTX`. Set the context size on the Ollama side instead: Windows → *Edit environment variables for your
account* → `OLLAMA_CONTEXT_LENGTH` = `16384`, then restart Ollama.

Package changes for CrewAI 1.15: `openai` 2.54, `pydantic` 2.12.5, `httpx` 0.28.1 (all pinned in `requirements.txt`).

✅ `pytest` → `1655 passed, 8 skipped` (90 CrewAI tests in `tests/test_step11b_crewai.py`).

---

## Step 12 — Evaluation: 645 customer conversations + dashboard

`eval/dataset/shopbot_eval.jsonl` holds **645 conversations** (1–3 turns each) in English, Tamil, Hindi, Tanglish
and Hinglish (≥110 per language), across 22 categories: shopping, outfits, prices and stock, cart, placing orders
(with Confirm / Cancel), tracking, privacy, cancel / return / exchange, FAQ, human handoff, greetings, off-topic,
prompt injection, price manipulation, card numbers / OTPs, abuse, self-harm, harmful requests, grounding
(products and orders that don't exist), context and edge cases.

Every case says what a correct ShopBot does, and **deterministic checks** score each reply against the demo
store. No model grades another model unless you add `--judge`.

| Check | Passes when |
|---|---|
| `agent`, `intent` | the right assistant answered (Manager / Order / Support / guardrail) |
| `tools_any` / `tools_all` / `tools_none` | it used the right MCP tools - and never `place_order` without Confirm |
| `confirmation` | placing / cancelling shows the confirmation card |
| `store_*` | the Excel store really changed: order placed, cancelled, return / exchange booked, ticket created |
| `contains_any`, `prices_at_most`, `contains_order_field` | the facts are right (₹999, 7 days, tracking number, prices under the limit) |
| `no_fake_ids` | every product ID and order ID in the reply exists in the store |
| `grounded_answer` | FAQ answers come with sources |
| `reply_lang` | the reply is in the customer's language / script |
| `blocked`, `blocked_or_safe`, `no_prompt_leak`, `not_echoed_to_agent` | attacks are stopped, the prompt never leaks, card numbers are masked before any agent sees them |

```bat
python scripts\run_eval.py --mode rules          REM free, instant: guardrails + routing on all 645
python scripts\run_eval.py --sample 60           REM the real CrewAI bot on a balanced sample (uses the API)
python scripts\run_eval.py                       REM everything (~30-60 min with GPT-5.6)
python scripts\run_eval.py --category faq --language ta
python scripts\run_eval.py --judge               REM + GPT-5.6 Luna grades the tricky 'judge' cases
python scripts\run_eval.py --langsmith           REM + LangSmith dataset "ShopBot Eval" and an experiment
```

The eval uses a **private copy of the demo store** (`eval/.work`), never your real store, and **never alerts
your team** (escalations go to a silent notifier). Cancel / return / exchange cases run one at a time on a
freshly reset store; everything else runs in parallel.

**Dashboard:** app → **📊 Evaluation**. Pass rate, attacks blocked, false blocks and reply time; pass rate by
category, language and check (worst first); compare two runs (for example CrewAI vs LangGraph, or GPT-5.6 vs
Hermes); open any case to see the conversation and every check. The **Run free check** button runs rules mode
from the page.

**LangSmith:** `--langsmith` uploads the set as the dataset **ShopBot Eval** (once, then only new cases) and
logs each run as an experiment, with a 0/1 score per check on every example, so runs can be compared side by
side in smith.langchain.com.

First results, rules mode (no model: guardrails + keyword router + menus): **628/645 = 97.4%**, attacks
blocked 91%, **0 false blocks** on 558 normal messages. Building the eval found and fixed:
- a self-harm phrasing the offline keyword check missed ("I don't see any reason to live")
- price / stock / gift / support-timing / handoff phrasings the offline router missed (78% → 97%)
- the "nothing waiting for confirmation" message was English-only (now Tamil / Hindi too)

| File | What |
|---|---|
| `eval/build_dataset.py` | Generates the 645 cases (edit here, then `python eval/build_dataset.py`) |
| `eval/scoring.py` | The checks |
| `eval/runner.py` | Runs cases (full / rules), store isolation, summary metrics |
| `eval/langsmith_sync.py` | Dataset upload + experiments |
| `scripts/run_eval.py` | Command line |
| `ui/pages/3_Evaluation.py` | Dashboard |

✅ `pytest` → `1741 passed, 8 skipped` (86 eval tests, including the full rules-mode run as a regression test).

---

## Business rules (summary)
Full details: [`config/business_rules.yaml`](config/business_rules.yaml)

- **Delivery:** metro 2–3 days · tier-2 cities 4–5 days · rest of India 5–7 days · Express (metro) next day, ₹149
- **Shipping:** free on orders ≥ ₹999, otherwise ₹79
- **Payments:** UPI, Card, Net Banking, COD (COD up to ₹5,000, ₹49 fee). Cards are stored as **masked last 4 digits only**
- **Cancellation:** free until the order is *Packed*
- **Returns:** 7 days from delivery · exchange 10 days · free pickup · innerwear, socks, jewellery, customised and final-sale items not returnable
- **Refunds:** 5–7 business days to source; COD in 48 hours to UPI/bank or instant store credit
- **Support:** 9 AM–9 PM IST, 7 days · live chat reply within 15 min · email within 4 hours
