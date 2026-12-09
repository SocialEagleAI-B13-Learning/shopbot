# 🛍️ ShopBot — Agentic E-commerce Assistant for Fashion

**Team CartWise AI** · Buildathon project

ShopBot is a multi-agent shopping assistant for an Indian fashion store. Customers can
**place orders by chatting**, manage their cart, track deliveries, request returns, get FAQ
answers, and **reach a human support agent** in English, Tamil or Hindi.

## Architecture

```
Streamlit (Customer chat + Support console)
        │
FastAPI  ── Input / output guardrails (moderation, PII + card masking, injection check)
        │
Manager agent (LangGraph router, GPT-5.6 Luna)
   ├── Order agent   (GPT-5.6 Terra) ──► MCP order tools ──► Excel store (products, cart, orders)
   └── Support agent (GPT-5.6 Terra) ──► MCP FAQ tool (RAG, ChromaDB)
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
| `agents/` | Order, Support and Manager agents (LangGraph) | Steps 4–6 |
| `docs/faq/` | FAQ policy documents for RAG | Step 5 |
| `rag/` | Document loading, embeddings, retrieval | Step 5 |
| `guardrails/` | Moderation, PII/card masking, prompt-injection defence | Step 7 |
| `api/` | FastAPI app | Step 8 |
| `ui/` | Streamlit customer chat + support console | Step 9 |
| `n8n/` | Escalation workflow (Gmail + Slack) to import into n8n | Step 10 |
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
- every line `[ OK ]` (the three Step-10 `[WARN]` lines are fine), ending with `All good! Step 1 complete.`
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

`mcp_server/server.py` wraps `app/store.py` as an **MCP server** with 18 tools. Any MCP client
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
✅ Expected: `Connected to MCP server 'shopbot-store'`, the list of 18 tools, then OK/NO results; `395 passed`.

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
