# 04 · Frontends (CLI, REPL & Textual TUI)

Covers [`cli.py`](../src/shunya/cli.py), [`repl.py`](../src/shunya/repl.py), [`tui/app.py`](../src/shunya/tui/app.py), [`tui/commands.py`](../src/shunya/tui/commands.py), [`tui/turns.py`](../src/shunya/tui/turns.py), [`tui/markdown.py`](../src/shunya/tui/markdown.py), [`tui/themes.py`](../src/shunya/tui/themes.py), [`tui/format.py`](../src/shunya/tui/format.py), and [`tui/widgets/`](../src/shunya/tui/widgets/), with brief summaries for [`logo.py`](../src/shunya/tui/widgets/logo.py) and [`app.tcss`](../src/shunya/tui/app.tcss).

All three frontends are thin shells over `AgentSession`: they parse user input, expand `@` mentions, route slash commands through `core/commands.py`, render streaming deltas and `AgentEvent` notifications, and implement `confirm_command`.

---

## Control flow (TUI turn & overlay lifecycle)

```mermaid
flowchart TD
    KEY["Key event"] --> APR{"ApprovalBar active?"}
    APR -- Yes --> RES["y / a / n / esc -> Future.set_result()"]
    APR -- No --> OVL{"Overlay open?"}
    OVL -- "UsagePanel" --> CLOSE_U["esc / enter hides panel"]
    OVL -- "OptionPicker" --> NAV_P["up/down/enter/esc -> CommandsMixin"]
    OVL -- "MentionMenu" --> NAV_M["up/down/tab/enter/esc -> replace @range"]
    OVL -- "SlashMenu" --> NAV_S["up/down/tab/enter/esc -> execute slash"]
    OVL -- None --> HIST["up/down history (when idle) or Enter submit"]

    HIST -- Enter --> BUSY{"_busy?"}
    BUSY -- Yes --> DROP["Ignored today (no steering queue yet)"]
    BUSY -- No --> SLASH{"Slash command?"}
    SLASH -- Yes --> CMD["CommandsMixin._execute_slash_command()"]
    SLASH -- No --> WORK["TurnsMixin._run_turn() worker"]

    WORK --> DELTA["on_delta / on_reasoning -> buffers"]
    WORK --> EV["on_event -> _event_queue -> call_later(_drain_events)"]
    DELTA --> FLUSH["50ms timer: _flush_stream() under _flush_lock"]
    WORK --> FIN{"Outcome"}
    FIN -- ok --> DONE["_finish_turn(): drain, flush, check last_persist_error"]
    FIN -- cancel --> CXL["_cancel_turn(): drain, flush, mark cancelled"]
    FIN -- error --> FAIL["_fail_turn(): drop or mark failed, restore prompt"]
```

---

## Contracts & invariants

### CLI flags & exit codes ([`cli.py:48-211`](../src/shunya/cli.py#L48-L211))

| Flag | Behavior |
| --- | --- |
| `-p`, `--prompt` | Headless one shot mode; defaults permissions to `"deny"` unless `-y` is passed |
| `-m`, `--model` | Overrides `config.toml` `model` (and beats resumed session model) |
| `-y`, `--yes` | Sets `PermissionGate(mode="auto")` |
| `--no-tools` | Disables `bash` tool schema (chat only) |
| `--max-turns N` | Positive int cap (`>= 1`) on agent steps per user turn |
| `--no-session` | Disables `SessionStore` persistence |
| `-c`, `--continue` | Resumes latest session for `Path.cwd()` (mutually exclusive with `-r`) |
| `-r`, `--resume [SESSION]` | Resumes by ID/path, or opens interactive picker when omitted |
| `--tui` / `--repl` | Forces frontend (default: TUI when stdin and stdout are TTYs) |

Exit codes: `0` success (or cancelled picker), `1` `APIError`, `2` config/session error, `130` `KeyboardInterrupt`.

### Key bindings & overlay priority ([`tui/app.py:76-81`](../src/shunya/tui/app.py#L76-L81), [`L356-L512`](../src/shunya/tui/app.py#L356-L512))

Global bindings: `Ctrl+C` cancel turn (or quit when idle), `Esc` cancel turn, `Ctrl+L` clear/reset session, `Ctrl+Q` quit.
Input key precedence: `ApprovalBar` → `UsagePanel` → `OptionPicker` → `MentionMenu` → `SlashMenu` → multiline history (`Up`/`Down` when cursor is on first/last line and idle).

### Core invariants

1. **Untrusted text disables Rich markup:** Tool commands, outputs, errors, prompts, thinking text, and notices set `markup=False` (or `escape(...)` in CLI/REPL) so `[brackets]` in command output never crash rendering.
2. **Async race guards on menus:** `_SelectableMenu[T]` increments `_render_gen` on every update/hide and holds `_render_lock` so rapid typing cannot flash stale autocomplete rows ([`menus.py:58-90`](../src/shunya/tui/widgets/menus.py#L58-L90)).
3. **Serialized TUI updates:** Event draining uses `_event_lock` and stream flushing uses `_flush_lock`; `_finish_turn()`, `_cancel_turn()`, and `_fail_turn()` always drain events and flush buffers before clearing `_turn`.
4. **Clean approval cancellation:** `_reset_turn_state()` cancels any pending `_approval_future` and hides `ApprovalBar` so a cancelled turn never deadlocks waiting on approval ([`turns.py:378-396`](../src/shunya/tui/turns.py#L378-L396)).

---

## Module walkthrough

### `src/shunya/cli.py` (215 lines)
- **`run_headless()`** ([`L23-L35`](../src/shunya/cli.py#L23-L35)): Expands `@` mentions, calls `session.ask(expanded.llm_prompt, on_event=log_event_stderr)` (**no `on_delta`**), warns on `last_persist_error`, and writes final reply + trailing newline to stdout.
- **`_amain()`** ([`L101-L202`](../src/shunya/cli.py#L101-L202)): Loads `LLMConfig`, resolves permission mode, loads optional session (`-c` / `-r`), initializes `LLMClient` + `AgentSession`, and routes to `run_headless()`, `run_tui()`, or `run_repl()`. When resuming without `-m`, uses `loaded.model` and resolves its context window from the catalog.

### `src/shunya/repl.py` (420 lines)
- Imports `readline` for line editing/history (ignored on Windows).
- **`log_event_stderr()`** ([`L61-L98`](../src/shunya/repl.py#L61-L98)): Shared by headless and REPL modes; formats `$ cmd` previews (100 char cap), exit status/duration, compaction stats/failures, max turns, and retry delays.
- **`pick_session()`** ([`L125-L160`](../src/shunya/repl.py#L125-L160)): Lists up to 20 sessions for `cwd` (falling back to all directories). Returns `None` immediately when stdin is not a TTY.
- **`run_repl()`** ([`L203-L420`](../src/shunya/repl.py#L203-L420)): Handles slash commands via `core/commands.py`, expands mentions, streams LLM text to stdout while logging events to stderr (tracking `need_newline` so logs do not smash into streamed text), prompts `y/a/n` for bash approval, and prints `last_persist_error` and turn tokens.

### `src/shunya/tui/app.py` (772 lines)
- **Mount & chrome** ([`L173-L240`](../src/shunya/tui/app.py#L173-L240)): Registers `DEFAULT_THEME` plus custom themes from `~/.shunya/themes/`, renders workspace/context/model/thinking/permissions in `#footer-bar`, replays resumed history, focuses `#prompt`, starts 50ms flush and 100ms spinner timers, and triggers a silent background `/models` refresh if cache is stale (skipping when `self.is_headless`).
- **`_replay_history()`** ([`L242-L338`](../src/shunya/tui/app.py#L242-L338)): Reconstructs user messages (splitting `<attached-context>` labels via `_split_attached_context()`), compaction divider notices, reasoning blocks, Markdown replies, and collapsed `ToolCallCard` widgets matched by FIFO `call_id` queues.
- **Submission & overlays** ([`L514-L722`](../src/shunya/tui/app.py#L514-L722)): Handles history recording, `@` autocomplete detection on `TextArea.Changed`, slash command popup, mention insertion (trailing space after files, none after directories for step through), and `on_prompt_input_submitted()`.

### `src/shunya/tui/commands.py` (481 lines)
- Mixin owning all pickers (`settings`, `permissions`, `theme`, `logo`, `model`, `thinking`, `resume`), slash command dispatch (`_execute_slash_command()`), background model refresh (`_refresh_models_worker()`), logo persistence, and `_resume_session()` (using `core/commands.py` helpers).

### `src/shunya/tui/turns.py` (443 lines)
- **`_run_compact()` / `_run_turn()`** ([`L73-L128`](../src/shunya/tui/turns.py#L73-L128)): Exclusive Textual workers in group `"chat"`. Disables `PromptInput` while busy.
- **Event draining & streaming** ([`L130-L301`](../src/shunya/tui/turns.py#L130-L301)): Buffers reasoning and text deltas, drains `AgentEvent` objects sequentially, creates `ToolCallCard` widgets on `ToolCallStarted` (or lazily on `ToolCallFinished` for denials/invalid args), and updates `ShunyaMarkdown` every 50ms.
- **Turn endings & spinner** ([`L303-L443`](../src/shunya/tui/turns.py#L303-L443)): `_finish_turn()` checks `last_persist_error`; `_cancel_turn()` removes empty turns or marks `cancelled`; `_fail_turn()` removes tool free failed turns or marks `failed`, restoring the prompt into `#prompt` when empty. `_tick()` animates `SPINNER_FRAMES` and shows live elapsed time + estimated step tokens (`chars // 4`) in the input border.

### Rendering helpers & widgets
- [`markdown.py`](../src/shunya/tui/markdown.py) (149 lines): `ShunyaMarkdown` replaces fenced/indented blocks with `ShunyaCodeBlock` (language header, horizontal scroll, click to copy button with 1.4s `"copied"` reset, `ShunyaHighlightTheme`).
- [`themes.py`](../src/shunya/tui/themes.py) (188 lines): Graphite monochrome `DEFAULT_THEME` (`ansi=True`, `ansi_default` surface/background) + `theme_from_file()` (ignores malformed TOMLs silently) + `discover_themes()`.
- [`format.py`](../src/shunya/tui/format.py) (95 lines): `short_cwd`, `fmt_elapsed`, `fmt_tokens`, `context_ratio`, `context_accent` (amber ≥70%, coral ≥90%), `context_battery`, `context_bar`, `context_readout`, `single_line_command`.
- [`widgets/approval.py`](../src/shunya/tui/widgets/approval.py) (129 lines): Inline confirmation bar showing `cwd`, scrollable command, and `[y] allow once` / `[a] allow session` / `[n / esc] deny`.
- [`widgets/menus.py`](../src/shunya/tui/widgets/menus.py) (411 lines): `_SelectableMenu[T]` base class powering `SlashMenu`, `OptionPicker`, and `MentionMenu`.
- [`widgets/prompt.py`](../src/shunya/tui/widgets/prompt.py) (156 lines): Auto growing `TextArea` (1 to 8 lines); `Enter` submits, `Shift+Enter`/`Ctrl+J`/`Alt+Enter`/`Meta+Enter` inserts newline, `Ctrl+C` without selection delegates to `action_cancel_or_quit`.
- [`widgets/thinking.py`](../src/shunya/tui/widgets/thinking.py) (27 lines): Muted italic `Static(markup=False)`.
- [`widgets/tool_card.py`](../src/shunya/tui/widgets/tool_card.py) (138 lines): Collapsible `$ cmd` card (`markup=False`, `max-height: 16` scroll body, red tint on error).
- [`widgets/usage.py`](../src/shunya/tui/widgets/usage.py) (203 lines): Dismissible `UsagePanel` card + hover reveal `ContextRing` battery gauge.

### Brief note on `logo.py` & `app.tcss`
- [`widgets/logo.py`](../src/shunya/tui/widgets/logo.py) (639 lines): Loads ring/dot geometry from `assets/logo.svg` (falling back to 9 hardcoded rings). On Kitty/Ghostty (`supports_kitty_graphics()`), rasterizes anti aliased 320px RGBA PNG frames transmitted via Kitty Unicode placeholders (`U=1`); elsewhere falls back to 4 ring Braille. Runs 5 animation modes (`orbit`, `breath`, `wave`, `pendulum`, `counter`) at `0.1s` per frame, plus a standalone `_run_preview()`.
- [`app.tcss`](../src/shunya/tui/app.tcss) (330 lines): Defines full screen `#shell` layout, edge to edge transcript spacing, user/assistant/error/notice styling, Markdown table/blockquote/inline code rules, `#input-panel` border focus styles, narrow screen rules (`<84` cols), and `#footer-bar`.

---

## Edge cases & failure paths

| Scenario | Where | Current behavior | Risk / gap |
| --- | --- | --- | --- |
| `shunya -p "..."` headless execution | [`cli.py:23-26`](../src/shunya/cli.py#L23-L26) | Calls `session.ask()` without `on_delta` | Bypasses SSE `_parse_stream()` completely |
| User types while turn is running in TUI | [`app.py:604`](../src/shunya/tui/app.py#L604), [`turns.py:77`](../src/shunya/tui/turns.py#L77) | Prompt disabled and submit ignored | No steering or follow up queue (P0) |
| Long streaming Markdown reply | [`turns.py:288`](../src/shunya/tui/turns.py#L288) | `body.update(turn.step_text)` every 50ms | Full Markdown reparse can lag on huge responses |
| User pastes literal `<attached-context>` block | [`app.py:725-751`](../src/shunya/tui/app.py#L725-L751) | `rsplit()` strips trailing block on replay | Can mis split pasted text as an attachment |
| Manual `/compact` hits HTTP 429/503 | [`repl.py:242`](../src/shunya/repl.py#L242), [`turns.py:86`](../src/shunya/tui/turns.py#L86) | Calls `session.compact()` without `on_event` | Retries are silent during manual compaction |
| Blocking `input()` inside async REPL | [`repl.py:143`](../src/shunya/repl.py#L143), [`L218`](../src/shunya/repl.py#L218) | Synchronous `err_console.input()` | Blocks event loop while waiting for user input |
| Resuming session with incompatible thinking level | [`tui/commands.py:362-386`](../src/shunya/tui/commands.py#L362-L386) | Silently clamps `reasoning_effort` to `None` | No notice shown in transcript |
| Malformed custom theme TOML | [`tui/themes.py:148-169`](../src/shunya/tui/themes.py#L148-L169) | Returns `None` silently | User gets fallback theme with no error |
| CLI `-m` help text | [`cli.py:55`](../src/shunya/cli.py#L55) | Says `"Override the Sarvam model name."` | Slightly stale if OpenRouter is used |

---

## Review findings

| Severity | Finding | Location | Action |
| --- | --- | --- | --- |
| Bug (P0) | `run_headless()` skips `on_delta`, diverging from REPL/TUI SSE streaming | [`cli.py:23-26`](../src/shunya/cli.py#L23-L26) | Pass a no op `on_delta` (or stream flag) so all frontends share `_parse_stream()` ([`todo.txt`](../todo.txt)) |
| UX (P0) | TUI disables input while busy (no steering or follow up queue) | [`app.py:604`](../src/shunya/tui/app.py#L604), [`turns.py:77`](../src/shunya/tui/turns.py#L77) | Tracked in [`todo.txt`](../todo.txt) |
| Perf | `ShunyaMarkdown.update(turn.step_text)` reparses the entire reply every 50ms | [`turns.py:288`](../src/shunya/tui/turns.py#L288) | Optimize only if long streaming replies feel slow |
| Minor | Manual `/compact` omits `on_event`, hiding transient retry status | [`repl.py:242`](../src/shunya/repl.py#L242), [`turns.py:86`](../src/shunya/tui/turns.py#L86) | Pass `on_event` and handle `RequestRetrying` when `_compacting` |
| Minor | `_split_attached_context()` can mis split a literal pasted `<attached-context>` block | [`app.py:725-751`](../src/shunya/tui/app.py#L725-L751) | Store attachment metadata in JSONL if it ever becomes an issue |
| Minor | `theme_from_file()` swallows TOML errors silently | [`tui/themes.py:148-169`](../src/shunya/tui/themes.py#L148-L169) | Surface warning when explicitly selected theme fails to load |
| Minor | `on_resize()` triggers `_render_chrome()` unconditionally | [`app.py:344-347`](../src/shunya/tui/app.py#L344-L347) | Harmless today; leave as is |
| Minor | `cli.py` `-m` help copy mentions Sarvam only | [`cli.py:55`](../src/shunya/cli.py#L55) | Neutralize copy when OpenRouter support lands |
