# LangGraph and MCP

## The agent, twice

`agent.py` (plain Python) and `graph_agent.py` (LangGraph) run the same steps and
produce the same result; a test asserts they agree. Run either:

```bash
uwc triage samples/email_1.txt            # plain Python
uwc triage samples/email_1.txt --graph    # LangGraph
uwc graph                                 # print the graph as Mermaid
```

```mermaid
graph TD
  START([start]) --> extract
  extract -.ok.-> decide
  extract -.failed, attempts < 2.-> repair
  extract -.failed twice.-> human
  repair --> extract
  decide --> retrieve --> write_note --> check --> END([end])
  human --> END
```

| | Plain Python | LangGraph |
|---|---|---|
| Control flow | if/return in one function | Nodes + edges; branches and loops are explicit |
| State | Local variables | A typed `TriageState` passed between nodes; each node returns only what it changes |
| Retry / human hand-off | Inside `extract()` | A visible loop edge (`repair -> extract`) and a `human` node |
| Pause and resume, human approval | Build it yourself | Built in: compile with a checkpointer and `interrupt_before=["write_note"]` |
| Streaming progress to a UI | Build it yourself | `graph.stream(...)` yields each node's output |
| Cost | None | A dependency and new concepts |

When to choose the graph: branching that depends on model output, loops, parallel
tool calls, long running flows that must survive restarts, or a human approval step.
For five fixed steps, plain Python is enough; the graph earns its place as soon as the
flow branches, which is exactly what the repair and NEEDS_HUMAN paths do.

## MCP server

MCP (Model Context Protocol) is an open standard that lets an AI application discover
and call tools and read resources from a server, the way USB-C lets any device use any
charger. `mcp_server.py` exposes:

| Kind | Name | Needs a model |
|---|---|---|
| tool | `extract_submission(email)` | yes |
| tool | `triage_submission(email, use_graph=True)` | yes |
| tool | `ask_guidelines(question, line?)` | yes |
| tool | `check_rules(submission_json)` | no |
| resource | `guidelines://index` | no |
| resource | `guidelines://clause/{clause_id}` | no |

Tool descriptions come from the Python docstrings and the input schema from the type
hints: that is what the client's LLM reads to decide when and how to call a tool.

### Try it

```bash
# Interactive inspector in the browser (needs Node.js)
npx @modelcontextprotocol/inspector .venv/bin/uwc-mcp

# Claude Code
claude mcp add underwriting -- "$(pwd)/.venv/bin/uwc-mcp"
```

Claude Desktop: Settings, Developer, Edit Config, then add (use your own absolute path):

```json
{
  "mcpServers": {
    "underwriting-copilot": {
      "command": "/Users/YOU/underwriting-copilot-llama/.venv/bin/uwc-mcp"
    }
  }
}
```

Restart Claude Desktop and ask: *"Use the underwriting tools to triage this email: ..."*

### Points worth making in an interview

* MCP separates the **agent** (Claude, an IDE, a LangGraph app) from the **capabilities**
  (this server). Build a tool once, use it from any MCP client.
* Transports: stdio for local tools (this repo), streamable HTTP for remote servers,
  which then need auth (OAuth), rate limits and audit like any API.
* Security: a tool runs code with the server's permissions, so keep tools narrow, validate
  inputs (pydantic does it here), never pass secrets through tool arguments, and treat tool
  output as untrusted when it comes back into a model's context (prompt injection).
* MCP vs A2A: MCP connects an agent to tools and data; A2A connects agents to other agents.
