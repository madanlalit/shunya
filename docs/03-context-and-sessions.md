# 03 · Context, Mentions, Compaction & Sessions

Covers [`core/context.py`](../src/shunya/core/context.py), [`core/mentions.py`](../src/shunya/core/mentions.py), [`core/compaction.py`](../src/shunya/core/compaction.py), and [`core/sessions.py`](../src/shunya/core/sessions.py).

These modules assemble everything the model sees before and across turns: building the session system prompt, indexing and expanding `@file` mentions safely, summarizing older turns without breaking OpenAI tool pairing, and persisting append only JSONL transcripts that replay cleanly on resume.

---

## Control flow

```mermaid
flowchart TD
    subgraph Startup["Session start (once per session / reset)"]
        CWD["cwd"] --> ROOT["find_workspace_root() (.git)"]
        ROOT --> AG["load_instruction_files() (AGENTS.md)"]
        ROOT --> GIT["load_git_summary() (branch, status, log)"]
        AG --> SYS["build_system_prompt() -> messages[0]"]
        GIT --> SYS
    end

    subgraph Prompt["Per user prompt"]
        RAW["raw prompt"] --> EXP["expand_mentions() (_safe_resolve + _slice_attachment)"]
        EXP --> ATT["prompt + <attached-context> blocks"]
    end

    subgraph Compact["Compaction pipeline"]
        CHK{"context_tokens > window - reserve?"}
        CHK -- Yes --> CUT["find_cut_point() (never split tool pair)"]
        CUT -- "cut > 0" --> SER["serialize_messages() (2k tool output cap)"]
        SER --> SUM["summarize_messages() (tool free call)"]
        SUM --> MSG["[system, <summary>, *kept]"]
        MSG --> AC["SessionStore.append_compaction(first_kept_index)"]
    end

    subgraph Disk["JSONL append & replay"]
        TURN["append_turn(new_messages, usage, meta, reasoning)"] --> LOG["~/.shunya/sessions/*.jsonl"]
        AC --> LOG
        LOG --> LOAD["SessionStore.load()"]
        LOAD --> PROJ["[system, latest <summary>, *raw[first_kept_index:]]"]
    end
```

---

## Contracts & invariants

### Limits & budgets

| Module | Constant | Value | Location |
| --- | --- | --- | --- |
| `context.py` | `MAX_INSTRUCTION_BYTES` | `16_384` bytes per `AGENTS.md` | [`context.py:10`](../src/shunya/core/context.py#L10) |
| `context.py` | `MAX_STATUS_LINES` | `30` lines | [`context.py:11`](../src/shunya/core/context.py#L11) |
| `context.py` | `GIT_TIMEOUT_SECONDS` | `2.0s` per git call | [`context.py:12`](../src/shunya/core/context.py#L12) |
| `mentions.py` | `MAX_INDEXED_FILES` | `10_000` | [`mentions.py:11`](../src/shunya/core/mentions.py#L11) |
| `mentions.py` | `MAX_FILE_BYTES` | `24_000` bytes per attachment | [`mentions.py:12`](../src/shunya/core/mentions.py#L12) |
| `mentions.py` | `MAX_TOTAL_ATTACH_BYTES` | `60_000` bytes total | [`mentions.py:13`](../src/shunya/core/mentions.py#L13) |
| `compaction.py` | `DEFAULT_RESERVE_TOKENS` | `16_384` | [`compaction.py:13`](../src/shunya/core/compaction.py#L13) |
| `compaction.py` | `DEFAULT_KEEP_RECENT_TOKENS` | `20_000` | [`compaction.py:14`](../src/shunya/core/compaction.py#L14) |
| `compaction.py` | `MAX_SERIALIZED_TOOL_OUTPUT` | `2_000` chars (60% head / 40% tail) | [`compaction.py:15`](../src/shunya/core/compaction.py#L15) |
| `sessions.py` | `SESSION_VERSION` | `1` | [`sessions.py:17`](../src/shunya/core/sessions.py#L17) |
| `sessions.py` | `MAX_TITLE_LEN` | `64` chars | [`sessions.py:18`](../src/shunya/core/sessions.py#L18) |

### JSONL session record schema

Written by [`sessions.py:158-263`](../src/shunya/core/sessions.py#L158-L263):

| `type` | Key fields | Purpose |
| --- | --- | --- |
| `session` | `version`, `id`, `created_at`, `cwd`, `model`, `system_prompt` | Header line (always line 1) |
| `message` | `ts`, `message`, optional `meta` (tool), optional `reasoning` (assistant) | Raw conversation message in append order |
| `compaction` | `ts`, `summary`, `first_kept_index`, `tokens_before` | Non destructive checkpoint into `raw_messages` |
| `usage` | `ts`, `usage`, `last_usage` | Cumulative and latest context token snapshot |

### Core invariants

1. **System prompt is frozen per session:** Built once in `AgentSession.__post_init__()` (or `reset()`), keeping the prompt prefix stable across turns for KV cache hits.
2. **Mentions cannot escape `cwd`:** `_safe_resolve()` rejects leading `/`, `\x00`, and any path whose resolved target fails `relative_to(root.resolve())` ([`mentions.py:236-245`](../src/shunya/core/mentions.py#L236-L245)).
3. **Dynamic fence escaping:** `expand_mentions()` computes `max(3, longest_fence + 1)` backticks so embedded Markdown code blocks never break `<attached-context>` fences ([`mentions.py:345-349`](../src/shunya/core/mentions.py#L345-L349)).
4. **Tool groups are never split during compaction:** `_is_valid_cut_boundary()` accepts only `role == "user"` or `role == "assistant"` with no `tool_calls` ([`compaction.py:118-125`](../src/shunya/core/compaction.py#L118-L125)).
5. **Non destructive history projection:** Compaction never rewrites or deletes prior lines from JSONL; `SessionStore.load()` reconstructs `[system, format_compaction_message(last_summary), *raw_messages[first_kept_index:]]` and keeps only `tool_meta` / `reasoning` at or after `first_kept_index` ([`sessions.py:442-466`](../src/shunya/core/sessions.py#L442-L466)).
6. **Lazy file creation:** `start_new()` assigns a filename without creating `~/.shunya/sessions/` until the first `append_turn()` writes at least one message ([`sessions.py:134-169`](../src/shunya/core/sessions.py#L134-L169)).

---

## Module walkthrough

### `src/shunya/core/context.py` (138 lines)
- **`find_workspace_root()`** ([`L15-L21`](../src/shunya/core/context.py#L15-L21)): Walks parent directories looking for `.git` (matches directories and git worktree files). Falls back to resolved `cwd`.
- **`load_instruction_files()`** ([`L24-L56`](../src/shunya/core/context.py#L24-L56)): Reads `AGENTS.md` from workspace root and `cwd` (deduplicated), truncating each to `16_384` bytes with `errors="replace"`.
- **`load_git_summary()`** ([`L76-L98`](../src/shunya/core/context.py#L76-L98)): Runs 3 git commands (`rev-parse --abbrev-ref HEAD`, `status --short`, `log -n 3 --oneline`) with a `2.0s` timeout each; returns `None` if outside a git repo.
- **`build_system_prompt()`** ([`L101-L138`](../src/shunya/core/context.py#L101-L138)): Assembles persona, OS/`cwd`/root, `bash` guidance (when `tools_enabled`), loaded `AGENTS.md` sections, and git context.

### `src/shunya/core/mentions.py` (350 lines)
- **Active token & fuzzy ranking** ([`L74-L115`](../src/shunya/core/mentions.py#L74-L115)): `_ACTIVE_MENTION_RE` ignores email addresses (`foo@bar.com`) by requiring start of line or delimiter before `@`. `fuzzy_score()` rewards exact match (`+120`), prefix (`+60`), word boundaries (`+16`), consecutive chars (`+18`), and penalizes span and length.
- **Indexing & search** ([`L122-L233`](../src/shunya/core/mentions.py#L122-L233)): `list_workspace_files()` prefers `git ls-files -z --cached --others --exclude-standard` (respecting `.gitignore`), falling back to `os.walk` while skipping `_SKIP_DIRS` and dot directories. `MentionIndex.search()` scopes strictly inside a directory when the prefix before the last `/` matches a known directory and adds `+10` to directory scores for step through completion.
- **Attachment slicing & expansion** ([`L236-L350`](../src/shunya/core/mentions.py#L236-L350)): `_slice_attachment()` skips known binary extensions and files containing `\x00` in the first 4,096 bytes. Line range slices (`@path:start-end`) operate on up to `512_000` bytes before applying the byte budget. `expand_mentions()` deduplicates labels and stops attaching once `remaining <= 0`.

### `src/shunya/core/compaction.py` (283 lines)
- **Token estimation & trigger** ([`L87-L115`](../src/shunya/core/compaction.py#L87-L115)): Uses `max(1, ceil(chars / 4))` with a 16 char envelope overhead per message (counts `content` and `tool_calls` names/arguments). `should_compact()` returns `True` when `context_tokens > max(0, context_window - reserve_tokens)`.
- **Cut point selection** ([`L118-L176`](../src/shunya/core/compaction.py#L118-L176)): `find_cut_point()` accumulates tokens backward until hitting `keep_recent_tokens`, then walks further back if needed to reach a valid cut boundary. Returns `None` if `cut_index <= 0`. `find_manual_cut_point()` adds a fallback keeping just the last `user` turn (or last valid boundary) on shorter sessions.
- **Serialization & summarization** ([`L179-L283`](../src/shunya/core/compaction.py#L179-L283)): `serialize_messages()` renders `[User]`, `[Assistant]`, `[Assistant tool call]`, and `[Tool result]` (capped at 2,000 chars) inside `<conversation>` tags. When `previous_summary` exists, wraps it in `<previous-summary>` and uses `UPDATE_SUMMARIZATION_PROMPT`. Raises `RuntimeError` if the model returns an empty summary. `format_compaction_message()` and `extract_compaction_summary()` round trip via exact prefix/suffix strings.

### `src/shunya/core/sessions.py` (489 lines)
- **Replay metadata** ([`L54-L113`](../src/shunya/core/sessions.py#L54-L113)): `ToolReplayMeta` stores `call_id`, `command`, `is_error`, `exit_code`, and `duration_s` alongside `role: "tool"` messages so the TUI can rebuild collapsed cards faithfully. `LoadedSession` carries `tool_meta` as FIFO `deque` lists per `call_id` (handling duplicate IDs) and `reasoning_by_index` keyed to the projected `messages` indices.
- **Appends** ([`L158-L263`](../src/shunya/core/sessions.py#L158-L263)): `append_turn()` writes header (if first write), messages with optional `meta`/`reasoning`, and `usage`, then flushes and bumps `_raw_message_count`. `append_compaction()` computes `first_kept_index = max(0, _raw_message_count - max(0, kept_count))` and appends `compaction` + `usage`.
- **Listing & lookup** ([`L265-L378`](../src/shunya/core/sessions.py#L265-L378)): `_read_summary()` streams line by line (O(1) memory per line) so huge bash outputs do not bloat RAM when opening `/resume`. `resolve_path()` checks direct path, `sessions_dir / ref`, exact ID, then unique ID prefix.
- **Loading** ([`L380-L489`](../src/shunya/core/sessions.py#L380-L489)): Validates line 1 is a JSON object with `type == "session"`, silently skips corrupt subsequent lines, projects context from the latest `compaction` record, and remaps `reasoning_by_index` with `msg_offset`.

---

## Edge cases & failure paths

| Scenario | Where | Current behavior | Risk / gap |
| --- | --- | --- | --- |
| Intermediate directory has `AGENTS.md` or `~/.shunya/AGENTS.md` exists | [`context.py:24-35`](../src/shunya/core/context.py#L24-L35) | Loads only root and `cwd` `AGENTS.md` | Global or nested repo instructions are ignored (P1) |
| Huge file referenced with `@big.log:1-20` | [`mentions.py:257-270`](../src/shunya/core/mentions.py#L257-L270) | Calls `target.read_bytes()` fully before slicing `[:512_000]` | Wastes RAM/IO on multi hundred MB logs |
| Filename with spaces in `@src/data [v2]/parser.py` | [`mentions.py:39`](../src/shunya/core/mentions.py#L39) | `_SUBMIT_MENTION_RE` stops at whitespace | Cannot attach paths containing spaces |
| Reversed line range `@file.py:20-5` | [`mentions.py:271-273`](../src/shunya/core/mentions.py#L271-L273) | Clamps `e_line = max(s_line, ...)` | Silently attaches only line 20 |
| New file created mid session | [`mentions.py:192-197`](../src/shunya/core/mentions.py#L192-L197) | `MentionIndex` stays cached until `reset()` / resume | Newly created files missing from `@` autocomplete |
| Single gigantic turn exceeds `context_window - reserve_tokens` | [`compaction.py:155-157`](../src/shunya/core/compaction.py#L155-L157) | `find_cut_point()` returns `None` | Auto compaction cannot shrink a single turn |
| Git status changes mid session | [`context.py:134-136`](../src/shunya/core/context.py#L134-L136) | Frozen in `messages[0]` at start | Great for KV cache hits, though git snapshot becomes stale |
| `resolve_path()` by ID or prefix | [`sessions.py:364-378`](../src/shunya/core/sessions.py#L364-L378) | Scans all session files (`limit=10_000`) | Linear scan gets slower after thousands of sessions |
| Compaction summary is empty | [`compaction.py:279-281`](../src/shunya/core/compaction.py#L279-L281) | Raises `RuntimeError` | Auto compaction emits `CompactionFailed` and continues |
| Corrupt trailing line after crash | [`sessions.py:410-416`](../src/shunya/core/sessions.py#L410-L416) | Silently skipped during `load()` | Safe recovery, though lost line is not logged |

---

## Review findings

| Severity | Finding | Location | Action |
| --- | --- | --- | --- |
| Efficiency | `_slice_attachment()` calls `read_bytes()` on the entire file even when slicing a small line range | [`mentions.py:257-267`](../src/shunya/core/mentions.py#L257-L267) | Open file and read at most `512_000` bytes when `is_slice` is True |
| P0 Hook | `build_system_prompt()` keeps `messages[0]` static (already good for KV caching), and `compaction.py` keeps recent turns verbatim | [`context.py:101-138`](../src/shunya/core/context.py#L101-L138), [`compaction.py:128-158`](../src/shunya/core/compaction.py#L128-L158) | Keep prefix stable when adding P0 steering/cache headers ([`todo.txt`](../todo.txt)) |
| Edge case | `find_cut_point()` returns `None` when a single oversized turn exceeds the threshold | [`compaction.py:128-158`](../src/shunya/core/compaction.py#L128-L158) | Partly mitigated once P0 temp file truncation keeps tool results small |
| Edge case | `_SUBMIT_MENTION_RE` cannot match paths containing spaces | [`mentions.py:39`](../src/shunya/core/mentions.py#L39) | Optional quoted syntax (`@"path with spaces"`) later |
| Edge case | `MentionIndex` never refreshes when the workspace changes mid session | [`mentions.py:187-197`](../src/shunya/core/mentions.py#L187-L197) | Add lightweight TTL or refresh on new turn / `/model` |
| P1 | `load_instruction_files()` ignores `~/.shunya/AGENTS.md` and intermediate parent dirs | [`context.py:24-35`](../src/shunya/core/context.py#L24-L35) | Tracked in [`todo.txt`](../todo.txt) |
| P1 | `SessionStore` is strictly linear (no `id` / `parent_id` branching) | [`sessions.py:158-263`](../src/shunya/core/sessions.py#L158-L263) | Tracked in [`todo.txt`](../todo.txt) |
| Minor | `summarize_messages()` drops `reasoning` text when estimating tokens | [`compaction.py:87-99`](../src/shunya/core/compaction.py#L87-L99) | Fine since reasoning is not sent back in follow up turns |
