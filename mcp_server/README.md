# RG Memory MCP server

Hash Sphere memory for any MCP client: Claude, OpenAI, Gemini, Grok and others.

- **Endpoint:** `https://api.rg.dev-swat.com/mcp` (also `https://api.resonantgenesis.xyz/mcp`), streamable HTTP
- **Auth:** an RG API key: `Authorization: Bearer RG-…` (create one in the app or with `POST /auth/api-keys`)

| Tool | What it does |
|---|---|
| `memory_query(query, limit?, agent_dsid?)` | Recall by meaning (12-D Hash Sphere, facts, graph). With `agent_dsid`, also that agent's private notes and its collective knowledge |
| `memory_write(content, agent_dsid?, signature?, signed_at?)` | Save to your memory. With a DSID signature, the memory is attributed to that agent |
| `memory_share(content, agent_dsid, signature, signed_at)` | Add general, non-personal knowledge to the agent's collective memory. A signature is required, and personal content is refused |
| `memory_verify(memory_id)` | Returns the memory's proof: its commitment in your Class U chain (or the agent's Class A chain), the signed round receipt, and its inclusion in the public DSID-P log |

## Connect

**Claude Code**
```bash
claude mcp add --transport http rg-memory https://api.rg.dev-swat.com/mcp --header "Authorization: Bearer RG-…"
```

**OpenAI Responses API**
```python
tools=[{"type": "mcp", "server_label": "rg-memory", "server_url": "https://api.rg.dev-swat.com/mcp",
        "headers": {"Authorization": "Bearer RG-…"}, "require_approval": "never"}]
```

**OpenAI Agents SDK**
```python
from agents.mcp import MCPServerStreamableHttp
rg = MCPServerStreamableHttp(params={"url": "https://api.rg.dev-swat.com/mcp",
                                     "headers": {"Authorization": "Bearer RG-…"}})
```

**Gemini CLI** (`~/.gemini/settings.json`)
```json
{"mcpServers": {"rg-memory": {"httpUrl": "https://api.rg.dev-swat.com/mcp",
                              "headers": {"Authorization": "Bearer RG-…"}}}}
```

**Grok and other clients:** use any client that supports remote streamable-HTTP MCP servers with a custom `Authorization` header.

## Signed writes (DSID-P)

The agent signs canonical JSON with its Ed25519 DSID key:

```python
import hashlib, time
from dsid import KeyPair                       # DSID-P reference library
from dsid.encoding import b64u_encode, canonical_json

agent = KeyPair.load("agent.key")
content = "When rate limited, back off exponentially with jitter."
iat = int(time.time() * 1000)
msg = canonical_json({"aud": "rg-memory", "content": "sha256:" + hashlib.sha256(content.encode()).hexdigest(),
                      "iat": iat, "typ": "rg/memory-share"})        # "rg/memory-write" for memory_write
args = {"content": content, "agent_dsid": agent.dsid, "signature": b64u_encode(agent.sign(msg)), "signed_at": iat}
```

The server refuses signatures that are more than 10 minutes old (so a captured write can't be replayed), forged signatures, and personal data in collective memory.

## Test

`python3 mcp_server/e2e_test.py` creates a throwaway user and key and runs every tool through the public endpoint. The last run passed 13/13.
