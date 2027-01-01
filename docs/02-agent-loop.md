# 02 · Agent Loop, Client, Tools & Permissions

Covers [`core/client.py`](../src/shunya/core/client.py), [`core/tools.py`](../src/shunya/core/tools.py), [`core/permissions.py`](../src/shunya/core/permissions.py), and [`core/agent.py`](../src/shunya/core/agent.py).

These four modules implement the runtime execution engine: sending OpenAI compatible chat requests over HTTP or SSE with retry handling, validating and authorizing `bash` calls, executing bounded subprocesses with process group cleanup, and maintaining valid conversation history across multi step turns and failures.

---

## Control flow

```mermaid
stateDiagram-v2
    [*] --> AutoCompactCheck: AgentSession.ask()
    AutoCompactCheck --> Compacting: auto_compact & should_compact()
    Compacting --> PrepareTurn: CompactionFinished or CompactionFailed
    AutoCompactCheck --> PrepareTurn: otherwise

    PrepareTurn --> CallingLLM: record turn_start, append user msg
    CallingLLM --> Retrying: 408/429/5xx or RequestError & not emitted
    Retrying --> CallingLLM: sleep backoff / Retry-After
    CallingLLM --> CheckingReply: ModelResponse

    CheckingReply --> Finalizing: no tool_calls or tools disabled
    CheckingReply --> ExecutingTools: has tool_calls

    ExecutingTools --> ValidateArgs: next tc
    ValidateArgs --> AppendToolErr: unknown tool or invalid JSON
    ValidateArgs --> AwaitingApproval: valid bash args
    AwaitingApproval --> AppendToolErr: denied
    AwaitingApproval --> RunningBash: allow_once / allow_session / auto
    RunningBash --> AppendToolOut: ToolResult (or timeout error)
    AppendToolErr --> ExecutingTools: more tc
    AppendToolOut --> ExecutingTools: more tc
    ExecutingTools --> CallingLLM: batch done & under max_turns
    ExecutingTools --> Finalizing: max_turns reached

    Finalizing --> [*]: append assistant msg + append_turn()
    CallingLLM --> RolledBack: BaseException / cancel
    RunningBash --> RolledBack: BaseException / cancel
    AwaitingApproval --> RolledBack: CancelledError
    RolledBack --> [*]: del messages[turn_start:], restore last_usage
```

---

## Contracts & invariants

### `AgentEvent` stream emitted via `on_event`

Defined in [`core/agent.py:34-87`](../src/shunya/core/agent.py#L34-L87):

| Event | Fields | Emitted when |
| --- | --- | --- |
| `ToolCallStarted` | `call_id`, `command` | Right before `run_bash()` starts (only for approved valid `bash` calls) |
| `ToolCallFinished` | `call_id`, `command`, `result`, `duration_s` | Every tool call outcome (success, exit error, timeout, denial, invalid args, unknown tool) |
| `MaxTurnsReached` | `limit` | Loop hits `max_turns` before a final text reply |
| `CompactionStarted` | none | Before auto compaction attempt |
| `CompactionFinished` | `result` | After auto compaction returns a `CompactionResult` |
| `CompactionFailed` | `error` | Auto compaction raised an exception (turn continues) |
| `RequestRetrying` | `attempt`, `max_retries`, `delay_s`, `reason` | Transient HTTP or network failure before retry sleep |

### Core constants

| Module | Constant | Value | Location |
| --- | --- | --- | --- |
| `client.py` | `RETRYABLE_STATUS_CODES` | `{408, 429, 500, 502, 503, 504}` | [`client.py:20`](../src/shunya/core/client.py#L20) |
| `client.py` | `DEFAULT_MAX_RETRIES` | `3` | [`client.py:21`](../src/shunya/core/client.py#L21) |
| `client.py` | `DEFAULT_RETRY_BASE_DELAY` / `MAX` | `0.5s` / `10.0s` | [`client.py:22-23`](../src/shunya/core/client.py#L22-L23) |
| `tools.py` | `DEFAULT_TIMEOUT` (`MIN`..`MAX`) | `60s` (`1`..`300`) | [`tools.py:16-18`](../src/shunya/core/tools.py#L16-L18) |
| `tools.py` | `MAX_OUTPUT_CHARS` | `20_000` chars (65% head / 35% tail) | [`tools.py:19`](../src/shunya/core/tools.py#L19) |
| `tools.py` | `MAX_STREAM_BYTES` | `80_000` bytes (65% head / 35% tail) | [`tools.py:20`](../src/shunya/core/tools.py#L20) |
| `tools.py` | `TERM_GRACE_SECONDS` | `2.0s` before `SIGKILL` | [`tools.py:22`](../src/shunya/core/tools.py#L22) |

### Core invariants

1. **No duplicate visible output on retry:** `LLMClient.chat()` wraps `on_delta` and `on_reasoning` to flip `emitted = True`; retries stop once any text or reasoning chunk was emitted ([`client.py:153-168`](../src/shunya/core/client.py#L153-L168), [`L197-L224`](../src/shunya/core/client.py#L197-L224)). Partial `tool_calls` deltas do **not** flip `emitted`, so retrying safely discards incomplete tool call buffers.
2. **Process group cleanup:** On POSIX (`os.name != "nt"`), `run_bash()` passes `start_new_session=True` and signals the entire process group with `SIGTERM`, then `SIGKILL` after `2.0s`, so child processes do not leak on timeout or cancel ([`tools.py:88-113`](../src/shunya/core/tools.py#L88-L113), [`L199-L254`](../src/shunya/core/tools.py#L199-L254)).
3. **Valid tool pairing on error or cancel:** On any `BaseException`, `AgentSession.ask()` deletes `messages[turn_start:]` and restores `last_usage`, leaving zero dangling `assistant.tool_calls` entries ([`agent.py:467-471`](../src/shunya/core/agent.py#L467-L471)). Cumulative `usage` is intentionally kept because tokens were already billed.
4. **Non interactive bash defaults to deny:** `PermissionGate.authorize()` denies whenever `mode == "deny"` or `prompt_fn is None` ([`permissions.py:48-50`](../src/shunya/core/permissions.py#L48-L50)).

---

## Module walkthrough

### `src/shunya/core/client.py` (420 lines)
- **Data types** ([`L26-L56`](../src/shunya/core/client.py#L26-L56)): `APIError`, `TokenUsage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), `ToolCall`, and `ModelResponse` (includes `finish_reason` and `reasoning`).
- **`LLMClient.list_models()`** ([`L93-L123`](../src/shunya/core/client.py#L93-L123)): Sends `GET /models` with optional `If-None-Match` (`timeout=8.0s`). Returns `(None, etag)` on HTTP `304`; otherwise normalizes via `normalize_api_models()`.
- **`LLMClient.chat()`** ([`L125-L238`](../src/shunya/core/client.py#L125-L238)): Streams SSE (`stream: true`, `stream_options: {"include_usage": True}`) only when `on_delta` or `on_reasoning` is supplied; otherwise posts plain JSON. On HTTP errors in streaming mode, calls `await resp.aread()` before `raise_for_status()` so error bodies are available for `APIError` detail text. Retries honor `Retry-After` (seconds or HTTP date) clamped to `retry_max_delay`, or exponential backoff with `0.8` to `1.2` jitter.
- **Parsers** ([`L241-L420`](../src/shunya/core/client.py#L241-L420)): `_parse_stream()` reads `data:` lines until `[DONE]`, surfaces in stream `error` objects as `APIError`, merges streamed `tool_calls` deltas by integer `index`, reads both `reasoning_content` and `reasoning`, and captures the trailing `usage` event. `_normalize_tool_call()` converts dict `arguments` via `json.dumps`. `_parse_usage()` reads only prompt, completion, and total tokens.

### `src/shunya/core/tools.py` (262 lines)
- **Schema & helpers** ([`L15-L85`](../src/shunya/core/tools.py#L15-L85)): Exposes only `bash` (`command` required, optional integer `timeout`). `clamp_timeout()` rejects `bool` and non finite floats, truncates floats with `int()`, and clamps to `[1, 300]`.
- **`_BoundedBuffer` & stream draining** ([`L116-L165`](../src/shunya/core/tools.py#L116-L165)): Keeps bounded head (65%) and rolling tail (35%) byte buffers in memory while draining `stdout` and `stderr` in 16 KB chunks so runaway output cannot exhaust RAM.
- **`run_bash()`** ([`L189-L262`](../src/shunya/core/tools.py#L189-L262)): Opens `stdin=DEVNULL` so commands never block waiting for input. Runs `stdout_task`, `stderr_task`, and `wait_task` via `asyncio.wait_for(gather(...))`. Timeout terminates the process group and returns `is_error=True` with partial output; `CancelledError` shields termination and cancels reader tasks in `finally` before re raising. `_format_output()` joins stdout, `[stderr]`, timeout/empty notice, and `[exit code: N]`, then calls `truncate_output()`.

### `src/shunya/core/permissions.py` (59 lines)
- **`PermissionGate`** ([`L30-L59`](../src/shunya/core/permissions.py#L30-L59)): Stores `mode` (`"ask"`, `"auto"`, `"deny"`) and `_allow_all_session`. `"allow_session"` sets `_allow_all_session = True` until `reset()`.

### `src/shunya/core/agent.py` (527 lines)
- **Argument validation** ([`L123-L152`](../src/shunya/core/agent.py#L123-L152)): `_parse_bash_args()` rejects invalid JSON, non dict payloads, empty/non string `command`, and `bool` or non finite `timeout`.
- **Lifecycle methods** ([`L179-L276`](../src/shunya/core/agent.py#L179-L276)): `__post_init__()` resolves `cwd`, builds `system_prompt`, initializes `messages`, and calls `store.start_new()` lazily. `from_loaded()` attaches the existing store and restores `messages`, `usage`, `last_usage`, and `last_summary`. `reset()` rebuilds context, clears counters, resets `_allow_all_session`, and starts a fresh lazy session.
- **`compact()`** ([`L278-L364`](../src/shunya/core/agent.py#L278-L364)): Strips any existing summary message from `active` while retaining `prev_summary`, picks a manual or auto cut point, calls `summarize_messages()` (forwarding `on_event` retries), replaces `self.messages`, updates `self.usage` and `self.last_usage` (estimated tokens after compaction), and writes `append_compaction()`.
- **`ask()`** ([`L366-L471`](../src/shunya/core/agent.py#L366-L471)): Checks `auto_compact` once at entry, appends the user message, loops up to `max_turns` calling `client.chat()`, persists on completion or `max_turns`, and rolls back `messages[turn_start:]` on `BaseException`.
- **`_execute_tool_call()`** ([`L473-L527`](../src/shunya/core/agent.py#L473-L527)): Runs sequentially for each `ToolCall`: checks name == `"bash"`, parses args, authorizes through `PermissionGate`, emits `ToolCallStarted`, executes `run_bash()`, emits `ToolCallFinished`, and returns `(ToolResult, ToolReplayMeta)`.

---

## Edge cases & failure paths

| Scenario | Where | Current behavior | Risk / gap |
| --- | --- | --- | --- |
| Single long turn exceeds context window | [`agent.py:366-405`](../src/shunya/core/agent.py#L366-L405) | `should_compact()` checked only once before `while` loop | 20 bash calls returning 15k chars each can overflow API limit mid turn |
| Model hits output token cap (`finish_reason == "length"`) | [`agent.py:424-445`](../src/shunya/core/agent.py#L424-L445) | Field parsed in `client.py`, ignored in `agent.py` | Truncated tool JSON triggers parse error; truncated text looks complete |
| Cancel (`Esc` / `Ctrl+C`) after several completed bash edits | [`agent.py:467-471`](../src/shunya/core/agent.py#L467-L471) | Rolls back all of `messages[turn_start:]` | Disk stays modified while agent loses memory of completed edits |
| Large bash output (>20k chars or >80KB bytes) | [`tools.py:116-186`](../src/shunya/core/tools.py#L116-L186) | Head/tail truncation drops middle permanently; can nest markers | Model loses key error lines and must re run commands |
| API returns `Retry-After: 60` | [`client.py:376-386`](../src/shunya/core/client.py#L376-L386) | Clamped to `max_delay = 10.0s` | Retries too early against strict rate limits |
| Cached prompt tokens returned by provider | [`client.py:410-420`](../src/shunya/core/client.py#L410-L420) | `_parse_usage()` ignores `prompt_tokens_details.cached_tokens` | Cannot measure KV cache hit rate or INR savings |
| `PermissionGate` in `ask` vs `auto` | [`permissions.py:41-59`](../src/shunya/core/permissions.py#L41-L59) | Binary all or nothing gating | Prompts on harmless read commands or allows destructive commands unchecked |
| Unknown tool or malformed bash JSON | [`agent.py:480-496`](../src/shunya/core/agent.py#L480-L496) | Emits `ToolCallFinished` without `ToolCallStarted` | Consumers counting only `ToolCallStarted` miss these calls |
| Stream `tool_calls` delta lacks `index` or `id` | [`client.py:322-352`](../src/shunya/core/client.py#L322-L352) | Defaults `index` to `0`, synthesizes `call_{idx}` | Two simultaneous calls without `index` would merge into index `0` |
| `append_compaction()` fails with `OSError` | [`agent.py:345-355`](../src/shunya/core/agent.py#L345-L355) | Sets `last_persist_error`; keeps compacted `self.messages` | In memory context and on disk JSONL diverge |
| `clamp_timeout(1.9)` | [`tools.py:78-85`](../src/shunya/core/tools.py#L78-L85) | `int(1.9)` truncates down to `1` | Minor rounding surprise |

---

## Review findings

| Severity | Finding | Location | Action |
| --- | --- | --- | --- |
| Bug (P0) | No mid turn compaction check inside the `while` tool loop | [`agent.py:366-405`](../src/shunya/core/agent.py#L366-L405) | Check `should_compact()` after appending tool results before next API step |
| Bug (P0) | `finish_reason == "length"` is silently ignored | [`agent.py:424-445`](../src/shunya/core/agent.py#L424-L445) | Handle truncation explicitly (warn/continue instead of parsing broken JSON) |
| Bug (P0) | Turn rollback on cancel wipes already executed bash steps from history | [`agent.py:467-471`](../src/shunya/core/agent.py#L467-L471) | Persist each completed tool batch and only roll back an incomplete step ([`todo.txt`](../todo.txt)) |
| Bug (P0) | Oversized bash output drops middle permanently and can trigger nested truncation markers | [`tools.py:116-186`](../src/shunya/core/tools.py#L116-L186) | Write full output to a temp file and return its path in one truncation notice ([`todo.txt`](../todo.txt)) |
| P0 Hook | `_parse_usage()` drops `prompt_tokens_details.cached_tokens` | [`client.py:410-420`](../src/shunya/core/client.py#L410-L420) | Extend `TokenUsage` for KV cache tracking + INR cost ([`todo.txt`](../todo.txt)) |
| UX (P0) | `PermissionGate` has no bash command pattern rules | [`permissions.py:30-59`](../src/shunya/core/permissions.py#L30-L59) | Allow safe read patterns while gating destructive commands ([`todo.txt`](../todo.txt)) |
| Edge case | `Retry-After` clamped to `10.0s` even when server asks for longer wait | [`client.py:382-383`](../src/shunya/core/client.py#L382-L383) | Consider a separate higher cap for explicit `Retry-After` headers |
| Edge case | `LLMClient.chat()` sends `reasoning_effort` blindly if a caller skips clamping | [`client.py:146-147`](../src/shunya/core/client.py#L146-L147) | Keep callers clamping via `resolve_reasoning_effort()` |
| Minor | `compact()` accepts `on_event`, but manual `/compact` callers omit it | [`agent.py:278-334`](../src/shunya/core/agent.py#L278-L334) | Wire retry notices in REPL and TUI manual compaction |
