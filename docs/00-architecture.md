# shunya · Architecture & Internals

`shunya` is a minimal coding agent harness built in Python (3.12+, `httpx2`, `rich`, `pygments`, `textual`) with only the `bash` tool. It separates a small core loop (`shunya.core`) driven by a stateless API client from three thin frontends: headless CLI (`-p`), plain interactive REPL (`--repl`), and full screen Textual TUI (`--tui`).

---

## 1. Full turn flow: user input → final reply

```mermaid
flowchart TD
    U["User input (cli / repl / tui)"] --> SL{"Slash command?"}
    SL -- Yes --> CMD["Dispatch via core/commands.py"]
    CMD --> OUT["Output / updated state"]

    SL -- No --> EXP["expand_mentions() (core/mentions.py)"]
    EXP --> CMP{"auto_compact & should_compact()?"}

    CMP -- Yes --> SUM["compact(manual=False) -> summarize_messages()"]
    SUM -- ok --> PCOMP["Replace history with [system, summary, *kept] + append_compaction()"]
    SUM -- error --> CFAIL["Emit CompactionFailed (turn continues)"]
    PCOMP --> START
    CFAIL --> START
    CMP -- No --> START["Record turn_start + append user message"]

    START --> LLM["LLMClient.chat() (POST /chat/completions, SSE)"]
    LLM -- "408/429/5xx or RequestError (nothing emitted yet)" --> LLM
    LLM --> USAGE["Update usage & last_usage"]

    USAGE --> HAS{"tool_calls & tools_enabled?"}
    HAS -- No --> DONE["Append assistant message + append_turn()"]
    DONE --> OUT

    HAS -- Yes --> ASST["Append assistant tool_calls message"]
    ASST --> LOOP["For each tc in reply.tool_calls"]
    LOOP --> VAL{"name == 'bash' & valid JSON?"}
    VAL -- No --> TERR["ToolResult(is_error=True)"]
    VAL -- Yes --> PERM{"PermissionGate.authorize()"}
    PERM -- Denied --> TERR
    PERM -- Allowed --> BASH["run_bash() (process group, 80KB cap, 20k truncation)"]
    BASH --> TRES["ToolResult(output, is_error, exit_code)"]
    TERR --> APP["Append role='tool' message"]
    TRES --> APP
    APP --> MORE{"More tool_calls in batch?"}
    MORE -- Yes --> LOOP
    MORE -- No --> MAX{"max_turns reached?"}
    MAX -- No --> LLM
    MAX -- Yes --> MERR["Emit MaxTurnsReached + append notice + append_turn()"]
    MERR --> OUT

    LLM -. "BaseException / cancel" .-> RB["Rollback: del messages[turn_start:], restore last_usage"]
    BASH -. "BaseException / cancel" .-> RB
    RB --> OUT
```

### Summary of one turn

1. **Startup ([`cli.py:101-202`](../src/shunya/cli.py#L101-L202)):** `main()` parses args, `LLMConfig.load()` validates `SARVAM_API_KEY` + `~/.shunya/config.toml` + model catalog, optionally loads a saved session (`-c` / `-r`), creates `LLMClient` + `AgentSession`, then routes to `run_headless()`, `run_tui()`, or `run_repl()`.
2. **Permission default:** `-y` → `"auto"`, `-p` (headless) → `"deny"`, interactive REPL/TUI → `"ask"`.
3. **Mention expansion ([`mentions.py:307`](../src/shunya/core/mentions.py#L307)):** `@path` and `@path:start-end` tokens are resolved safely under `cwd` and appended inside `<attached-context>` blocks (capped per file and total).
4. **Pre turn auto compaction ([`agent.py:366`](../src/shunya/core/agent.py#L366), [`compaction.py:107-128`](../src/shunya/core/compaction.py#L107-L128)):** If `context_tokens > context_window - reserve_tokens`, older turns are summarized via a completion with no tools while keeping recent tokens verbatim and never splitting a `tool_calls` → `tool` sequence. Failures emit `CompactionFailed` and do **not** block the turn.
5. **Agent loop ([`agent.py:403`](../src/shunya/core/agent.py#L403)):** Calls `LLMClient.chat()` repeatedly until the model returns no `tool_calls`, `--no-tools` is active, or `max_turns` is hit. Streaming SSE is used when `on_delta` or `on_reasoning` is passed (REPL and TUI; currently **not** `run_headless()`).
6. **Tool execution ([`agent.py:473`](../src/shunya/core/agent.py#L473), [`permissions.py:41`](../src/shunya/core/permissions.py#L41), [`tools.py:189`](../src/shunya/core/tools.py#L189)):** Validates `tc.name == "bash"` and JSON args, checks `PermissionGate.authorize()`, launches `bash` in its own process group (`os.name != "nt"`), bounds stdout/stderr in memory, truncates output to 20,000 chars (65% head / 35% tail), and kills the process group on timeout or cancellation.
7. **Persistence & rollback ([`agent.py:467`](../src/shunya/core/agent.py#L467), [`sessions.py:158-229`](../src/shunya/core/sessions.py#L158-L229)):** On success (or `max_turns`), `append_turn()` writes message records, `tool_meta`, reasoning text, and usage totals atomically to `~/.shunya/sessions/*.jsonl`. On any `BaseException` (API error, `Ctrl+C`, `Esc`), `messages[turn_start:]` is deleted and `last_usage` is restored so conversation history never contains dangling `tool_calls`, while cumulative `usage` stays intact since tokens were already billed.

---

## 2. Module dependency map

```mermaid
flowchart LR
    subgraph Frontends
        CLI["cli.py<br/>(argparse, headless)"]
        REPL["repl.py<br/>(plain loop, stderr log)"]
        TUI["tui/<br/>(app, turns, commands, widgets)"]
    end

    subgraph Core["src/shunya/core/"]
        CMD["commands.py<br/>(slash registry + helpers)"]
        MEN["mentions.py<br/>(@file fuzzy index + expand)"]
        AGT["agent.py<br/>(AgentSession + AgentEvent)"]
        CMP["compaction.py<br/>(cut point + summarize)"]
        CTX["context.py<br/>(AGENTS.md + git summary)"]
        SES["sessions.py<br/>(JSONL append + replay)"]
        PRM["permissions.py<br/>(ask / auto / deny)"]
        TLS["tools.py<br/>(bash subprocess)"]
        CLI_API["client.py<br/>(httpx2 HTTP/SSE + retries)"]
        MOD["models.py<br/>(catalog + cache + overrides)"]
    end

    CFG["config.py<br/>(LLMConfig + atomic_write_text)"]
    MJSON["models.json<br/>(bundled snapshot)"]

    CLI --> REPL
    CLI --> TUI
    CLI --> MEN
    CLI --> AGT
    CLI --> CMD
    REPL --> MEN
    REPL --> AGT
    REPL --> CMD
    TUI --> MEN
    TUI --> AGT
    TUI --> CMD

    CMD --> MOD
    CMD --> CFG
    AGT --> CMP
    AGT --> CTX
    AGT --> SES
    AGT --> PRM
    AGT --> TLS
    AGT --> CLI_API
    CMP --> CLI_API
    SES --> CMP
    SES --> CFG
    CLI_API --> MOD
    CLI_API --> CFG
    MOD --> CFG
    MOD -.-> MJSON
```

Notice the clean layering:
- Frontends communicate with `AgentSession` purely through callbacks (`on_delta`, `on_reasoning`, `on_event`, `confirm_command`).
- `config.py` sits at the bottom with no root imports from `core/` (only a lazy import of `lookup_context_window()`).
- `core/` has zero imports from `cli.py`, `repl.py`, or `tui/`.

---

## 3. Core runtime state & disk layout

### What `AgentSession` owns in memory

| Field | Role |
| --- | --- |
| `messages` | Live OpenAI format list sent to `/chat/completions`: `[system, (optional <summary>), *active_messages]` |
| `system_prompt` | Built once per session (or reset/resume) from OS, `cwd`/root, `bash` rules, `AGENTS.md`, and `git` summary |
| `usage` | Cumulative billed tokens across turns and compactions |
| `last_usage` | Last reported token snapshot (used for context % and auto compact trigger) |
| `last_turn_usage` | Tokens spent during the most recent `ask()` call |
| `last_summary` | Inner text of the latest compaction checkpoint |
| `permissions` | `PermissionGate` holding `mode` (`ask`/`auto`/`deny`) and session scoped `allow_all` flag |
| `store` | Optional `SessionStore` writing append only JSONL under `~/.shunya/sessions/` |

### Files on disk under `~/.shunya/`

```text
~/.shunya/
├── config.toml              # Root runtime settings (base_url, model, timeout, theme, logo, reasoning_effort, context_window)
├── models.json              # Optional user overrides & custom/provisioned models
├── cache/
│   └── models.json          # Cached GET /models response + ETag + fetched_at (24h TTL)
├── themes/
│   └── *.toml               # Optional custom Textual themes (+ ~/.shunya/theme.toml)
└── sessions/
    └── YYYYMMDD-HHMMSS_<id>.jsonl   # Append only log: session header, message/meta/reasoning, compaction, usage
```

---

## 4. Key design invariants

1. **Single tool surface:** Only `bash` is exposed to the model (`BASH_TOOL_SCHEMA`).
2. **Valid OpenAI message pairing:** Every `assistant` message with `tool_calls` is matched with `role: "tool"` replies; compaction cut points never split a tool group; failures roll back the entire incomplete turn.
3. **Never retry after output is visible:** `LLMClient.chat()` retries HTTP `408/429/500/502/503/504` and `RequestError` only while `emitted is False`.
4. **Non destructive compaction:** Compaction appends a `compaction` record with `first_kept_index` to JSONL without deleting prior messages from disk; `SessionStore.load()` projects `[system, <summary>, *raw[first_kept_index:]]`.
5. **Lazy session files:** Starting a new session picks a path in memory, creating the JSONL file only when the first turn completes.
6. **Atomic config & cache updates:** `config.toml` and `cache/models.json` are always written via temp file + `os.replace()`.

---

## 5. Documentation index

| Doc | Scope | Status |
| --- | --- | --- |
| [00-architecture.md](00-architecture.md) | High level turn flow, dependency map, state & invariants | Done |
| [01-config-models-commands.md](01-config-models-commands.md) | `config.py`, `core/models.py`, `core/commands.py`, `models.json` | Done |
| [02-agent-loop.md](02-agent-loop.md) | `core/client.py`, `core/tools.py`, `core/permissions.py`, `core/agent.py` | Done |
| [03-context-and-sessions.md](03-context-and-sessions.md) | `core/context.py`, `core/mentions.py`, `core/compaction.py`, `core/sessions.py` | Done |
| [04-frontends.md](04-frontends.md) | `cli.py`, `repl.py`, `tui/` (brief summary for `logo.py` & `app.tcss`) | Done |
| [review-findings.md](review-findings.md) | Consolidated review findings ranked by severity and mapped to [`../todo.txt`](../todo.txt) | Done |
