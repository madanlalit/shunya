# Review Findings (Consolidated)

All findings collected during the full review of `shunya` at commit `89eab24`, ranked by severity and mapped to [`../todo.txt`](../todo.txt).

Already fixed in commit `89eab24`: shared command helpers extracted into `core/commands.py`, `repl.py` split from `cli.py`, atomic writes consolidated in `config.py`, popup menu boilerplate deduplicated in `menus.py`, streaming `_read_summary()` in `sessions.py`, `finally` task cleanup on cancel in `tools.py`, compaction `on_retry` forwarded in auto compaction, and `last_persist_error` surfaced in `TurnsMixin._finish_turn()`.

---

## P0: Fix before daily driving

| # | Area | Finding | Location | `todo.txt` |
| --- | --- | --- | --- | --- |
| 1 | `core/tools.py` | Oversized bash output drops the middle permanently (80KB byte buffer + 20k char truncation can nest markers). Write full output to a temp file and return its path. | [`tools.py:116-186`](../src/shunya/core/tools.py#L116-L186) | Yes |
| 2 | `core/agent.py` | `should_compact()` runs only once before the `while` loop; one multi step bash turn can blow past `context_window`. | [`agent.py:366-405`](../src/shunya/core/agent.py#L366-L405) | Add |
| 3 | `core/agent.py` | `except BaseException:` rolls back all completed bash steps in `messages[turn_start:]` even though files on disk stayed modified. Persist per completed step. | [`agent.py:467-471`](../src/shunya/core/agent.py#L467-L471) | Yes |
| 4 | `core/agent.py` | `reply.finish_reason == "length"` is parsed by `client.py` but never checked in `agent.py`. | [`agent.py:424-445`](../src/shunya/core/agent.py#L424-L445) | Yes |
| 5 | `tui/` | Input is disabled and ignored while `_busy`; no steering or follow up message queue. | [`app.py:604`](../src/shunya/tui/app.py#L604), [`turns.py:77`](../src/shunya/tui/turns.py#L77) | Yes |
| 6 | `core/permissions.py` | Binary `ask` vs `auto` gating has no bash command pattern rules (prompts on `ls`/`cat` or allows `rm -rf`). | [`permissions.py:30-59`](../src/shunya/core/permissions.py#L30-L59) | Yes |
| 7 | `core/client.py`, `models.json` | `_parse_usage()` drops `prompt_tokens_details.cached_tokens`, and INR pricing in `models.json` is never used. Wire into KV cache / cost tracking. | [`client.py:410-420`](../src/shunya/core/client.py#L410-L420), [`models.json:22-27`](../src/shunya/models.json#L22-L27) | Yes |
| 8 | `cli.py` | `run_headless()` skips `on_delta`, bypassing `LLMClient._parse_stream()` used by REPL/TUI. | [`cli.py:23-26`](../src/shunya/cli.py#L23-L26) | Yes |

---

## Bugs (non P0, quick fixes)

| # | Area | Finding | Location |
| --- | --- | --- | --- |
| 9 | `core/commands.py` | `refresh_model_catalog()` returns `status="updated"` and reloads the stale cache even when `save_model_cache()` raises `OSError`. | [`commands.py:271-281`](../src/shunya/core/commands.py#L271-L281) |
| 10 | `core/models.py` | `_merge_model()` wipes `base.context_length` when `~/.shunya/models.json` specifies `"context_length": null` or an invalid int. | [`models.py:201-203`](../src/shunya/core/models.py#L201-L203) |
| 11 | `core/models.py` | `ModelInfo.supports_tools` is parsed and cached but never enforced before sending `BASH_TOOL_SCHEMA`. | [`models.py:170`](../src/shunya/core/models.py#L170) |

---

## Edge cases & UX decisions

| # | Area | Finding | Location |
| --- | --- | --- | --- |
| 12 | `core/commands.py` | `/model` is session only, yet switching models deletes global `reasoning_effort` from `config.toml` (while `/thinking` persists globally). | [`commands.py:240-245`](../src/shunya/core/commands.py#L240-L245) |
| 13 | `config.py` | Hardcodes `SARVAM_API_KEY`; consider minimal OpenRouter env/URL support without a full multi provider layer. | [`config.py:225`](../src/shunya/config.py#L225) |
| 14 | `core/client.py` | `Retry-After` headers are clamped to `10.0s`, which can retry too early under strict rate limits. | [`client.py:382-383`](../src/shunya/core/client.py#L382-L383) |
| 15 | `core/mentions.py` | `_slice_attachment()` calls `read_bytes()` on the whole file even when slicing a short line range (`@file:1-20`). | [`mentions.py:257-267`](../src/shunya/core/mentions.py#L257-L267) |
| 16 | `core/mentions.py` | `_SUBMIT_MENTION_RE` stops at spaces (cannot attach paths like `src/data [v2]/parser.py`), and `MentionIndex` stays stale until `reset()` / resume. | [`mentions.py:39`](../src/shunya/core/mentions.py#L39), [`L187-L197`](../src/shunya/core/mentions.py#L187-L197) |
| 17 | `core/compaction.py` | `find_cut_point()` returns `None` when a single oversized turn exceeds `context_window - reserve_tokens`. | [`compaction.py:128-158`](../src/shunya/core/compaction.py#L128-L158) |
| 18 | `repl.py`, `tui/turns.py` | Manual `/compact` does not pass `on_event`, so compaction retries are silent. | [`repl.py:242`](../src/shunya/repl.py#L242), [`turns.py:86`](../src/shunya/tui/turns.py#L86) |
| 19 | `core/sessions.py` | `resolve_path()` scans all sessions (`limit=10_000`) for ID/prefix lookups; `append_compaction()` failure diverges in memory vs on disk state. | [`sessions.py:364-378`](../src/shunya/core/sessions.py#L364-L378), [`agent.py:345-355`](../src/shunya/core/agent.py#L345-L355) |
| 20 | `config.py` | `LLMConfig.load(config_path=custom)` leaks host `~/.shunya/` model files when `context_window` is omitted; error text for `reasoning_effort` omits `"default"`. | [`config.py:264-279`](../src/shunya/config.py#L264-L279) |

---

## Minor polish (do opportunistically)

| # | Area | Finding | Location |
| --- | --- | --- | --- |
| 21 | `tui/turns.py` | `body.update(turn.step_text)` reparses full Markdown every 50ms while streaming (optimize only if long replies lag). | [`turns.py:288`](../src/shunya/tui/turns.py#L288) |
| 22 | `config.py` | `save_config_value()` strips trailing inline `# comment` on replaced lines. | [`config.py:168-174`](../src/shunya/config.py#L168-L174) |
| 23 | `core/commands.py` | `parse_slash_command()` drops quotes/double spaces when callers rejoin `/compact` args. | [`commands.py:124-129`](../src/shunya/core/commands.py#L124-L129) |
| 24 | `tui/app.py` | `_split_attached_context()` can mis split a literal pasted `<attached-context>` block on replay. | [`app.py:725-751`](../src/shunya/tui/app.py#L725-L751) |
| 25 | `tui/themes.py` | `theme_from_file()` swallows malformed TOML errors silently. | [`themes.py:148-169`](../src/shunya/tui/themes.py#L148-L169) |
| 26 | `core/tools.py` | `clamp_timeout(1.9)` truncates down to `1` via `int()`. | [`tools.py:78-85`](../src/shunya/core/tools.py#L78-L85) |
| 27 | `cli.py` | `-m` help text says `"Override the Sarvam model name."` | [`cli.py:55`](../src/shunya/cli.py#L55) |
| 28 | `core/models.py` | `_sort_models()` pins `sarvam-105b` at rank `0`. | [`models.py:100-106`](../src/shunya/core/models.py#L100-L106) |
