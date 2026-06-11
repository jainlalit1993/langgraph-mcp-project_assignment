# Inventory Manager Agent

A LangGraph ReAct agent connected to a local Inventory MCP server. This agent manages stock stored in `data/inventory.json` and supports adding items, updating quantities, checking low stock, and generating reports.

---

## Project Structure

```
langgraph-mcp-project/
├── agent.py
├── requirements.txt
├── run.bat
├── README.md
├── data/
│   └── inventory.json
└── mcp_servers/
    └── inventory_server.py
```

---

## Setup & Installation

### Prerequisites

- Python 3.11 or higher
- An OpenAI API key

### Install dependencies

```bash
pip install -r requirements.txt
```

If you already have an older LangChain ecosystem installed, upgrade to the 1.x versions:

```bash
pip install "langgraph>=1.0.0" "langchain-openai>=1.0.0" "langchain>=1.0.0" "langchain-mcp-adapters>=0.1.0" "mcp[cli]>=1.2.0"
```

### Configure your API key

The project reads the key from a `.env` file or environment variable.

**Option A — .env file**:

```bash
OPENAI_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

**Option B — Environment variable**:

```bash
export OPENAI_API_KEY=sk-your-key-here
```

---

## How to Run

### Interactive chat

```bash
python -X utf8 agent.py
```

### Single query mode

```bash
python -X utf8 agent.py --query "Give me a full inventory report"
```

### Commands

| Command | Action                          |
|---------|---------------------------------|
| `help`  | Show example questions          |
| `clear` | Reset conversation memory       |
| `quit`  | Exit the agent                  |

---

## Inventory MCP Server

**File:** `mcp_servers/inventory_server.py`

This server exposes the following tools to the agent:

- `add_item(name, quantity, unit, reorder_threshold)` — add a new stock item
- `update_stock(name, quantity_change)` — increase or decrease stock quantity
- `list_low_stock()` — list items below reorder threshold
- `inventory_report()` — return totals and item details

The server keeps inventory in `data/inventory.json` and uses `FastMCP` with stdio transport.

---

## Agent Behavior

**File:** `agent.py`

The agent uses LangGraph and `langchain-mcp-adapters` to:

1. load the inventory tool definitions from the MCP server
2. send user messages to the LLM
3. execute tool calls when the LLM decides a tool is needed
4. return a final answer once the inventory request is complete

The agent is designed to use tools for any stock-related question, including updates, reports, and reorder alerts.

---

## Demo Queries

1. "We used 50 units of raw cotton today — update the stock"
2. "Which items are running low and need to be reordered?"
3. "Give me a full inventory report"

---

## Data File

Inventory is stored in `data/inventory.json` using the following schema:

```json
[
  {
    "name": "raw cotton",
    "quantity": 120,
    "unit": "units",
    "reorder_threshold": 50,
    "last_updated": "2026-06-11T00:00:00"
  }
]
```

The agent reads and writes to this file for all inventory operations.

---

## Notes

- The inventory tool implementation is self-contained in `mcp_servers/inventory_server.py`.
- The agent launches the MCP server as a subprocess and communicates over stdio.
- Human-in-the-loop mode is still supported by the existing `agent.py` chat flow.

---

## Human-in-the-Loop

Human-in-the-Loop is supported by the existing `agent.py` chat flow. When running interactively, the agent can pause before executing a tool call and ask you to approve or deny it.

---

## Extending the Project

### Add a new MCP server

1. Create `mcp_servers/my_server.py` with `@mcp.tool()` decorated functions
2. Add it to the `MultiServerMCPClient` config in `agent.py`

### Switch LLM

```python
# Anthropic Claude
from langchain_anthropic import ChatAnthropic
model = ChatAnthropic(model="claude-opus-4-6")

# Local Ollama
from langchain_ollama import ChatOllama
model = ChatOllama(model="llama3.2")
```

### Switch to remote MCP servers (HTTP transport)

```python
"my_remote_server": {
    "transport": "http",
    "url": "http://remote-host:8000/mcp",
    "headers": {"Authorization": "Bearer YOUR_TOKEN"},
}
```

---

## References

- [Model Context Protocol Specification](https://modelcontextprotocol.io/specification/2025-11-25)
- [langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters)
- [FastMCP Documentation](https://gofastmcp.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangGraph Human-in-the-Loop Guide](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
