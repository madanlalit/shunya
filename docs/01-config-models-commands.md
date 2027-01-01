# 01 · Config, Model Catalog & Shared Commands

Covers [`config.py`](../src/shunya/config.py), [`core/models.py`](../src/shunya/core/models.py), [`core/commands.py`](../src/shunya/core/commands.py), and [`models.json`](../src/shunya/models.json).

These modules form the foundation layer: they load and validate runtime settings, resolve model metadata (context windows, reasoning efforts, pricing), manage atomic writes under `~/.shunya/`, and provide shared slash command logic for both the REPL and TUI. They do **not** talk to the LLM API directly (except `refresh_model_catalog()` calling `session.client.list_models()`), execute tools, or render UI.

---

## Control flow

```mermaid
flowchart TD
    ENV["SARVAM_API_KEY (env)"] --> LOAD["LLMConfig.load()"]
    TOML["~/.shunya/config.toml"] --> LOAD
    CLI["CLI flag: -m / --model"] --> LOAD

    LOAD -->|"context_window omitted"| LOOKUP["lookup_context_window()"]
    BUNDLED["src/shunya/models.json"] --> CAT["load_model_catalog()"]
    CACHE["~/.shunya/cache/models.json"] --> CAT
    USER["~/.shunya/models.json"] --> CAT
    LOOKUP --> CAT

    CAT -->|"ModelCatalog"| CFG["Frozen LLMConfig"]
    CFG --> SESS["AgentSession + LLMClient"]

    CMD["User input: /model, /thinking, /resume, ..."] --> PARSE["parse_slash_command()"]
    PARSE --> HELPERS["core/commands.py helpers"]
    HELPERS -->|"save/delete root key"| WRITE["atomic_write_text()"]
    HELPERS -->|"GET /models (If-None-Match)"| REFRESH["refresh_model_catalog()"]
    REFRESH -->|"save/touch cache"| WRITE
    WRITE --> TOML
    WRITE --> CACHE
```

Model catalog override precedence (lowest → highest):

```text
src/shunya/models.json  ──(replaced if cache has ≥1 valid chat model)──▶  ~/.shunya/cache/models.json
                                                                                  │
                                                  (per field merge or append)     ▼
                                                                        ~/.shunya/models.json
```

---

## Contracts & invariants

### Files under `~/.shunya/`

Defined in [`config.py:15-20`](../src/shunya/config.py#L15-L20):

| Constant | Path | Written by |
| --- | --- | --- |
| `CONFIG_PATH` | `~/.shunya/config.toml` | `save_config_value()`, `delete_config_key()` |
| `THEMES_DIR` | `~/.shunya/themes` | Managed by user |
| `SESSIONS_DIR` | `~/.shunya/sessions` | `core/sessions.py` |
| `MODELS_CACHE_PATH` | `~/.shunya/cache/models.json` | `save_model_cache()`, `touch_model_cache()` |
| `USER_MODELS_PATH` | `~/.shunya/models.json` | Managed by user (overrides) |

### `config.toml` keys & defaults

Validated in [`config.py:22-40`](../src/shunya/config.py#L22-L40) and [`config.py:217-290`](../src/shunya/config.py#L217-L290):

| Key | Type / constraint | Default | Notes |
| --- | --- | --- | --- |
| `base_url` | non empty `str`, `http://` or `https://` | `https://api.sarvam.ai/v2` | Trailing `/` stripped |
| `model` | non empty `str` | `sarvam-105b` | Overridden by `-m` / `--model` |
| `timeout` | finite `int`/`float` > 0 (rejects `bool`) | `120.0` | Passed to `httpx2.AsyncClient` |
| `theme` | non empty `str` | `shunya-dark` | Resolved in TUI |
| `logo` | one of `orbit`, `breath`, `wave`, `pendulum`, `counter` | `orbit` | Lowercased |
| `reasoning_effort` | `default` or one of `none`, `low`, `medium`, `high`, `max` | `None` (model default) | Lowercased; `"default"` maps to `None` |
| `context_window` | `int` > 0 (rejects `bool`) | `lookup_context_window(model)` or `128_000` | Explicit value bypasses catalog |

### Core invariants

1. **Secrets are never printed in `repr(config)`:** `LLMConfig.api_key` uses `field(repr=False)` ([`config.py:208`](../src/shunya/config.py#L208)).
2. **Atomic config & cache writes:** `atomic_write_text()` writes to a sibling temp file via `tempfile.mkstemp`, swaps via `os.replace`, and unlinks the temp file on `OSError` ([`config.py:96-112`](../src/shunya/config.py#L96-L112)).
3. **TOML validated before write:** `_write_validated_toml()` parses the full updated string with `tomllib.loads()` before touching disk ([`config.py:142-150`](../src/shunya/config.py#L142-L150)).
4. **Root key edits never touch `[table]` sections:** `_split_top_level_toml()` splits strictly at the first line matching `^\s*\[` ([`config.py:133-139`](../src/shunya/config.py#L133-L139)).
5. **Standard (serverless) chat only filtering:** `_parse_model_entry()` drops non `chat` models, endpoints not ending in `/chat/completions`, and `access != "standard"` unless `include_provisioned=True` (used only for user overrides in `~/.shunya/models.json`) ([`models.py:131-175`](../src/shunya/core/models.py#L131-L175), [`models.py:296-309`](../src/shunya/core/models.py#L296-L309)).
6. **Cache freshness is 24h:** `DEFAULT_MODELS_TTL_SECONDS = 86_400`; missing `fetched_at` is treated as stale ([`models.py:14`](../src/shunya/core/models.py#L14), [`models.py:317-327`](../src/shunya/core/models.py#L317-L327)).

### Slash command registry

Defined in [`core/commands.py:43-89`](../src/shunya/core/commands.py#L43-L89):

| Canonical | Aliases | Usage | `takes_args` |
| --- | --- | --- | --- |
| `/new` | `clear` | none | `False` |
| `/resume` | none | `[id]` | `True` |
| `/model` | none | `[name\|refresh]` | `True` |
| `/thinking` | `think`, `reasoning` | `[level\|default]` | `True` |
| `/usage` | none | none | `False` |
| `/compact` | none | `[instructions]` | `True` |
| `/settings` | none | none | `True` |
| `/exit` | `quit` | none | `False` |

---

## Module walkthrough

### `src/shunya/config.py` (290 lines)
- **Validators** ([`L47-L93`](../src/shunya/config.py#L47-L93)): `_read_toml` treats a missing file as `{}` and wraps `OSError`/`TOMLDecodeError` in `ConfigError`. `_require_positive_float` and `_require_positive_int` explicitly reject `bool` (since `isinstance(True, int)` is `True` in Python) and non finite floats.
- **Persistence helpers** ([`L96-L202`](../src/shunya/config.py#L96-L202)): `atomic_write_text()` is shared with `core/models.py`. `save_config_value()` validates keys against `[A-Za-z0-9_-]+`, serializes values via `json.dumps(value)`, replaces in place or appends above the first `[table]` header, validates with `tomllib.loads()`, and swaps atomically. `delete_config_key()` exits early if the file or key is absent.
- **`LLMConfig.load()`** ([`L218-L290`](../src/shunya/config.py#L218-L290)): Requires `SARVAM_API_KEY` first, then reads and validates `config.toml`, applies the optional `model` CLI override, and lazily imports `lookup_context_window()` when `context_window` isn’t pinned in TOML.

### `src/shunya/core/models.py` (405 lines)
- **`ModelInfo`** ([`L17-L64`](../src/shunya/core/models.py#L17-L64)): Immutable record holding `id`, `display_name`, `context_length`, `supports_tools`, `access`, `status`, `reasoning`, and `pricing`. `supports_reasoning` checks `isinstance(self.reasoning, dict)`. `reasoning_efforts` normalizes entries to lowercase tuples; `default_reasoning_effort` normalizes the default.
- **Normalization & sorting** ([`L77-L234`](../src/shunya/core/models.py#L77-L234)): `_sort_models()` orders `standard` before provisioned, then `sarvam-105b`, then `sarvam-*`, then alphabetical. `normalize_api_models()` accepts `{"data": [...]}`, `{"models": [...]}`, or a raw `[...]` list and deduplicates by `id` (last entry wins).
- **Catalog layering** ([`L237-L314`](../src/shunya/core/models.py#L237-L314)): `_read_models_file()` silently returns `None` on missing/unreadable/corrupt JSON. `load_model_catalog()` loads bundled `models.json`, replaces the map completely if the cache yields ≥1 valid standard chat model, then merges `~/.shunya/models.json` overrides (preserving fields not present in the override, and allowing new custom/provisioned models).
- **Cache writes & lookups** ([`L330-L405`](../src/shunya/core/models.py#L330-L405)): `touch_model_cache()` refreshes `fetched_at` (and optionally `etag`) on HTTP `304`. `save_model_cache()` writes normalized `m.to_dict()` entries. `resolve_reasoning_effort()` returns `None` for `"default"` or unsupported levels, passes through unchanged when `info is None` (unknown custom model), and clamps otherwise.

### `src/shunya/core/commands.py` (344 lines)
- **Registry & parsing** ([`L91-L135`](../src/shunya/core/commands.py#L91-L135)): `_ALIAS_MAP` resolves canonical names and aliases without case sensitivity. `match_commands()` prefix matches both canonical names and aliases. `parse_slash_command()` uses `shlex.split()` with a `.split()` fallback on `ValueError`, returning canonical name for known commands or raw lowercase name for unknown ones (so callers can print `Unknown command: /foo`).
- **`format_usage()`** ([`L145-L166`](../src/shunya/core/commands.py#L145-L166)): Computes `ctx_used = last_usage.prompt_tokens + last_usage.completion_tokens`, clamps ratio to `1.0`, and formats model, context %, last turn, cumulative session totals, and optional session ID.
- **Shared command operations** ([`L169-L344`](../src/shunya/core/commands.py#L169-L344)):
  - `resolve_context_window()`: wraps `lookup_context_window(...) or DEFAULT_CONTEXT_WINDOW`.
  - `allowed_thinking_choices()`: falls back to `DEFAULT_REASONING_EFFORT_CHOICES` if model isn’t in catalog; returns `()` if `not info.supports_reasoning`; otherwise returns `info.reasoning_efforts`.
  - `switch_model()`: updates `session.model` and `session.context_window`; when the model actually changed, clears `session.reasoning_effort` and deletes `reasoning_effort` from `config.toml`.
  - `refresh_model_catalog()`: handles HTTP `304` (`unchanged` + `touch_model_cache`), empty list (`empty`), and normal update (`save_model_cache` + reload catalog + sync `session.context_window`).
  - `apply_thinking_level()`: handles `"default"` (deletes key), unsupported models, invalid levels, and valid levels (persists to `config.toml`).
  - `resume_loaded_session()`: resolves `loaded.model or session.model`, context window, and clamped `reasoning_effort`, then calls `AgentSession.from_loaded()` (lazy import avoids circular coupling).

### `src/shunya/models.json` (202 lines)
Bundled snapshot fetched `2026-12-23T21:32:53Z` with 9 serverless `standard`/`ga` models:
- **Sarvam:** `sarvam-105b` (128k, efforts `none/low/medium/high`, default `low`), `sarvam-105b-conversations` (32k, no reasoning block).
- **DeepSeek:** `deepseekv4.1-flash-1017`, `deepseekv4.1-flash-1017-interactive`, `deepseekv4.1-flash-1214` (all 1M, efforts `none/low/high/max`, default `high`).
- **Gemma / GLM / Qwen:** `gemma4` (262k, no reasoning block), `glm5.3` & `glm5.3-flash` (1M, `can_disable: false`, efforts `low/high/max`), `qwen38-27b` (262k, efforts `["none"]`).
- All 9 carry `pricing` in `INR` with `input`, `cached_input`, and `output` rates (currently unused at runtime).

---

## Edge cases & failure paths

| Scenario | Where | Current behavior | Risk / gap |
| --- | --- | --- | --- |
| Missing/blank `SARVAM_API_KEY` | [`config.py:225-229`](../src/shunya/config.py#L225-L229) | Raises `ConfigError` immediately | Hardcoded to Sarvam env var (no OpenRouter key fallback yet) |
| `config.toml` sets `reasoning_effort = "default"` | [`config.py:259-270`](../src/shunya/config.py#L259-L270) | Accepted and mapped to `None` | Error message on invalid value omits `"default"` |
| `save_config_value()` replaces a line with an inline `# comment` | [`config.py:168-174`](../src/shunya/config.py#L168-L174) | Overwrites the entire line | Drops the trailing comment silently |
| `LLMConfig.load(config_path=custom)` without `context_window` | [`config.py:272-279`](../src/shunya/config.py#L272-L279) | Reads real `~/.shunya/` cache/user model files | Leaks host state into isolated config loads |
| `~/.shunya/models.json` sets `"context_length": null` or invalid value | [`models.py:178-203`](../src/shunya/core/models.py#L178-L203) | `"context_length" in override` passes `None` | Silently wipes bundled `context_length` (falls back to 128k) |
| Corrupt `~/.shunya/cache/models.json` | [`models.py:237-244`](../src/shunya/core/models.py#L237-L244) | `_read_models_file()` returns `None`; falls back to bundled | Silent; `touch_model_cache()` also silently returns `None` |
| Model has `supports_tools: false` | [`models.py:170`](../src/shunya/core/models.py#L170) | Parsed and stored on `ModelInfo` | Never checked by `AgentSession` before sending `bash` schema |
| `save_model_cache()` fails with `OSError` during `/model refresh` | [`core/commands.py:271-281`](../src/shunya/core/commands.py#L271-L281) | Sets `warning`, reloads stale catalog, returns `status="updated"` | Caller reports `"refreshed N models"` using old catalog count |
| `/model` vs `/thinking` persistence | [`core/commands.py:229-250`](../src/shunya/core/commands.py#L229-L250), [`L312-L317`](../src/shunya/core/commands.py#L312-L317) | `/thinking` persists globally; `/model` is session only | Switching `/model` deletes the user’s global `reasoning_effort` |
| Unmatched quote or quoted double spaces in `/compact` | [`core/commands.py:124-129`](../src/shunya/core/commands.py#L124-L129) | `shlex.split()` strips quotes or falls back to `.split()` | Callers re join with `" "`, losing original quoting/spacing |
| `resume_loaded_session()` onto a model with fewer efforts | [`core/commands.py:320-344`](../src/shunya/core/commands.py#L320-L344) | Silently clamps `reasoning_effort` to `None` | No notice to user that thinking effort was dropped |
| `format_usage()` before first turn | [`core/commands.py:145-166`](../src/shunya/core/commands.py#L145-L166) | Shows `0 / 128,000 (0%)` | Doesn’t reflect system prompt tokens or `cached_input` / INR cost |

---

## Review findings

| Severity | Finding | Location | Action |
| --- | --- | --- | --- |
| Bug | `refresh_model_catalog()` returns `status="updated"` and reloads the stale catalog even when `save_model_cache()` raises `OSError` | [`core/commands.py:271-281`](../src/shunya/core/commands.py#L271-L281) | Return the in memory normalized `fetched` models (or a distinct failure status) instead of reloading stale disk state |
| Bug | `_merge_model()` wipes `base.context_length` if an override specifies `"context_length": null` or an invalid int | [`core/models.py:201-203`](../src/shunya/core/models.py#L201-L203) | Keep `base.context_length` when `_parse_int(ctx)` is `None` (unless explicit reset is intended) |
| Edge case | `supports_tools` is parsed in `ModelInfo` but never enforced anywhere | [`core/models.py:170`](../src/shunya/core/models.py#L170) | Disable `bash` tool (or warn) when `info.supports_tools is False` |
| UX / Design | `/model` is session only, yet switching models deletes global `reasoning_effort` from `config.toml` | [`core/commands.py:240-245`](../src/shunya/core/commands.py#L240-L245) | Decide whether model + thinking should both be session only or both persisted together |
| UX / Design | `config.py` hardcodes `SARVAM_API_KEY` even though user also uses OpenRouter | [`config.py:225`](../src/shunya/config.py#L225) | Add minimal OpenRouter env/URL support if needed without full multi provider framework |
| P0 Hook | `models.json` already ships `pricing` (`input`, `cached_input`, `output` in INR), completely unused today | [`models.json:22-27`](../src/shunya/models.json#L22-L27), [`core/commands.py:145-166`](../src/shunya/core/commands.py#L145-L166) | Wire into P0 KV cache / cost tracking in `/usage` |
| Minor | `config.py` error message for invalid `reasoning_effort` omits `"default"` | [`config.py:264-269`](../src/shunya/config.py#L264-L269) | Include `"default"` in `valid` |
| Minor | `save_config_value()` strips inline `# comment` on replaced lines | [`config.py:168-174`](../src/shunya/config.py#L168-L174) | Preserve trailing comment if present |
| Minor | `parse_slash_command()` drops quotes/spacing for free form `/compact` instructions | [`core/commands.py:124-129`](../src/shunya/core/commands.py#L124-L129) | Optionally pass raw tail string for `compact` |
| Minor | `_sort_models()` hardcodes `sarvam-105b` at rank 0 | [`models.py:100-106`](../src/shunya/core/models.py#L100-L106) | Fine while Sarvam comes first; revisit only if OpenRouter becomes primary |
