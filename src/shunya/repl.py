"""Plain interactive REPL and stderr event formatting for shunya."""

from __future__ import annotations

try:
    import readline  # noqa: F401 - enables line editing and history in input()
except ImportError:  # pragma: no cover - not available on Windows
    pass
import sys
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from shunya.core.agent import (
    AgentEvent,
    AgentSession,
    CompactionFailed,
    CompactionFinished,
    CompactionStarted,
    MaxTurnsReached,
    RequestRetrying,
    ToolCallFinished,
    ToolCallStarted,
)
from shunya.core.client import APIError
from shunya.core.commands import (
    apply_thinking_level,
    format_usage,
    parse_permission_mode,
    parse_slash_command,
    refresh_model_catalog,
    resume_loaded_session,
    switch_model,
)
from shunya.core.mentions import expand_mentions
from shunya.core.models import load_model_catalog
from shunya.core.permissions import ApprovalDecision, ApprovalRequest
from shunya.core.sessions import (
    LoadedSession,
    SessionError,
    SessionStore,
    SessionSummary,
)

err_console = Console(stderr=True, soft_wrap=True)


def _stream_stdout(chunk: str) -> None:
    sys.stdout.write(chunk)
    sys.stdout.flush()


def _format_cmd_preview(command: str) -> str:
    compact = " ".join(command.strip().splitlines())
    if len(compact) <= 100:
        return compact
    return compact[:99] + "…"


def log_event_stderr(event: AgentEvent, *, newline_before: bool = False) -> None:
    """Render an AgentEvent concisely to stderr for headless and REPL modes."""
    prefix = "\n" if newline_before else ""
    if isinstance(event, ToolCallStarted):
        err_console.print(
            f"{prefix}[dim]$ {escape(_format_cmd_preview(event.command))}[/]"
        )
    elif isinstance(event, ToolCallFinished):
        if event.result.is_error:
            lines = event.result.output.splitlines()
            detail = (
                f"exit {event.result.exit_code}"
                if event.result.exit_code is not None and event.result.exit_code != 0
                else (lines[0] if lines else "error")
            )
            err_console.print(f"[red]× {escape(detail)}[/]")
        else:
            dur = f" ({event.duration_s:.1f}s)" if event.duration_s >= 0.1 else ""
            err_console.print(f"[dim]✓ ok{dur}[/]")
    elif isinstance(event, MaxTurnsReached):
        err_console.print(f"[yellow]Reached max turns ({event.limit}).[/]")
    elif isinstance(event, CompactionStarted):
        err_console.print(f"{prefix}[dim]compacting context…[/]")
    elif isinstance(event, CompactionFinished):
        r = event.result
        err_console.print(
            f"[dim]compacted {r.summarized_count} msgs "
            f"({r.tokens_before:,} → {r.tokens_after:,} tok)[/]"
        )
    elif isinstance(event, CompactionFailed):
        err_console.print(
            f"{prefix}[yellow]auto-compaction failed: {escape(event.error)}[/]"
        )
    elif isinstance(event, RequestRetrying):
        err_console.print(
            f"{prefix}[yellow]{escape(event.reason)} — retrying "
            f"({event.attempt}/{event.max_retries}) in {event.delay_s:.1f}s…[/]"
        )


async def _repl_confirm(req: ApprovalRequest) -> ApprovalDecision:
    err_console.print(f"\n[bold]$ {escape(req.command)}[/]")
    while True:
        try:
            answer = err_console.input(
                "[dim]Run? [y]es / [a]lways (session) / [n]o: [/]"
            ).strip().lower()
        except EOFError:
            return "deny"
        if answer in ("y", "yes"):
            return "allow_once"
        if answer in ("a", "always"):
            return "allow_session"
        if answer in ("n", "no"):
            return "deny"
        err_console.print("[dim]Please enter y, a, or n.[/]")


def _fmt_session_line(idx: int, s: SessionSummary) -> str:
    when = s.updated_at[:16].replace("T", " ") if s.updated_at else "?"
    tok = f"  {s.total_tokens} tok" if s.total_tokens else ""
    return f"  [{idx}] {s.id}  {when}  ({s.message_count} msgs{tok})  {s.title}"


def pick_session(store: SessionStore, cwd: Path) -> LoadedSession | None:
    """List recent sessions and let the user pick one interactively."""
    sessions = store.list_sessions(cwd=cwd, limit=20)
    header = "Recent sessions for this directory:"
    if not sessions:
        sessions = store.list_sessions(cwd=None, limit=20)
        header = "No sessions for this directory. Recent sessions:"
    if not sessions:
        err_console.print("[dim]No saved sessions found.[/]")
        return None

    err_console.print(f"[bold]{header}[/]")
    for idx, s in enumerate(sessions, start=1):
        err_console.print(escape(_fmt_session_line(idx, s)))

    if not sys.stdin.isatty():
        return None

    while True:
        try:
            raw = err_console.input("\n[dim]Select number or ID (Enter to cancel): [/]").strip()
        except (EOFError, KeyboardInterrupt):
            err_console.print()
            return None
        if not raw:
            return None
        if raw.isdigit():
            pos = int(raw)
            if 1 <= pos <= len(sessions):
                return store.load(sessions[pos - 1].path)
            err_console.print("[dim]Invalid number.[/]")
            continue
        try:
            return store.load(raw)
        except SessionError as exc:
            err_console.print(f"[red]{escape(str(exc))}[/]")


def _repl_settings_picker(session: AgentSession) -> None:
    """Interactive numbered settings picker for the plain REPL."""
    err_console.print("[bold]Settings:[/]")
    err_console.print(f"  [1] permissions  ({escape(session.permissions.mode)})")
    err_console.print("  [2] theme        (TUI only)")
    err_console.print("  [3] logo         (TUI only)")
    try:
        choice = err_console.input(
            "[dim]Select setting (Enter to cancel): [/]"
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        err_console.print()
        return
    if choice in ("1", "permissions"):
        err_console.print("[bold]Permissions:[/]")
        err_console.print(
            f"  [1] ask   prompt before each bash command"
            f"{' (active)' if session.permissions.mode == 'ask' else ''}"
        )
        err_console.print(
            f"  [2] auto  run bash commands without prompting"
            f"{' (active)' if session.permissions.mode == 'auto' else ''}"
        )
        try:
            pick = err_console.input("[dim]Select mode (Enter to cancel): [/]").strip().lower()
        except (EOFError, KeyboardInterrupt):
            err_console.print()
            return
        if pick in ("1", "ask"):
            session.permissions.mode = "ask"
            err_console.print("[dim]permissions: ask[/]")
        elif pick in ("2", "auto"):
            session.permissions.mode = "auto"
            err_console.print("[dim]permissions: auto[/]")
    elif choice in ("2", "theme"):
        err_console.print("[dim]Theme switching is available in the TUI (--tui).[/]")
    elif choice in ("3", "logo"):
        err_console.print("[dim]Logo switching is available in the TUI (--tui).[/]")


async def run_repl(
    session: AgentSession,
    *,
    resumed_id: str | None = None,
    context_window: int = 128_000,
) -> int:
    """Run the interactive terminal loop."""
    err_console.print(
        f"[bold cyan]shunya[/] · model=[green]{escape(session.model)}[/] "
        "(Ctrl+C or Ctrl+D to exit)"
    )
    if resumed_id is not None:
        count = sum(1 for m in session.messages if m.get("role") != "system")
        tok = f" · {session.usage.total_tokens} tok" if session.usage.total_tokens else ""
        err_console.print(f"[dim]resumed {escape(resumed_id)} · {count} messages{tok}[/]")

    while True:
        try:
            user_input = err_console.input("\n[bold]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            err_console.print("\nBye.")
            return 0

        if not user_input:
            continue

        parsed_cmd = parse_slash_command(user_input)
        if parsed_cmd is not None:
            cmd_name, cmd_args = parsed_cmd
            if cmd_name == "exit":
                err_console.print("Bye.")
                return 0
            elif cmd_name == "new":
                session.reset()
                err_console.print("[dim]Started a new session.[/]")
            elif cmd_name == "usage":
                info = next(
                    (m for m in load_model_catalog().models if m.id == session.model),
                    None,
                )
                err_console.print(
                    escape(
                        format_usage(
                            session,
                            context_window,
                            pricing=info.pricing if info is not None else None,
                        )
                    )
                )
            elif cmd_name == "compact":
                instructions = " ".join(cmd_args).strip() or None
                err_console.print("[dim]compacting context…[/]")
                try:
                    result = await session.compact(instructions)
                except (APIError, RuntimeError) as exc:
                    err_console.print(f"[red]Error: {escape(str(exc))}[/]")
                else:
                    if result is None:
                        err_console.print("[dim]Nothing to compact yet.[/]")
                    else:
                        err_console.print(
                            f"[dim]compacted {result.summarized_count} msgs "
                            f"({result.tokens_before:,} → {result.tokens_after:,} tok)[/]"
                        )
            elif cmd_name == "model":
                if not cmd_args:
                    err_console.print(
                        f"[dim]model: {escape(session.model)} ({context_window:,} ctx)[/]"
                    )
                elif cmd_args[0].lower() == "refresh":
                    current = load_model_catalog()
                    try:
                        refreshed = await refresh_model_catalog(
                            session, etag=current.etag
                        )
                    except APIError as exc:
                        err_console.print(f"[red]Error: {escape(str(exc))}[/]")
                    else:
                        if refreshed.status == "unchanged":
                            err_console.print(
                                f"[dim]models up to date ({len(current.models)})[/]"
                            )
                        elif refreshed.status == "empty":
                            err_console.print(
                                "[dim]Model list endpoint returned no chat models.[/]"
                            )
                        else:
                            if refreshed.warning:
                                err_console.print(
                                    f"[yellow]Warning: failed to save model cache: {escape(refreshed.warning)}[/]"
                                )
                            context_window = session.context_window
                            merged = refreshed.catalog.models if refreshed.catalog else []
                            err_console.print(f"[dim]refreshed {len(merged)} models[/]")
                else:
                    new_model = " ".join(cmd_args).strip()
                    result = switch_model(session, new_model)
                    context_window = result.context_window
                    if result.warning:
                        err_console.print(f"[yellow]Warning: {escape(result.warning)}[/]")
                    err_console.print(
                        f"[dim]model: {escape(session.model)} ({context_window:,} ctx)[/]"
                    )
            elif cmd_name == "thinking":
                if not cmd_args:
                    catalog = load_model_catalog().models
                    info = next((m for m in catalog if m.id == session.model), None)
                    current = session.reasoning_effort or (
                        info.default_reasoning_effort if info is not None else None
                    ) or "default"
                    err_console.print(f"[dim]thinking: {escape(current)}[/]")
                else:
                    update = apply_thinking_level(session, cmd_args[0])
                    if update.warning:
                        err_console.print(f"[yellow]Warning: {escape(update.warning)}[/]")
                    if update.status == "default":
                        err_console.print("[dim]thinking: default[/]")
                    elif update.status == "unsupported":
                        err_console.print(
                            f"[dim]{escape(update.display_name)} does not support configurable thinking.[/]"
                        )
                    elif update.status == "invalid":
                        valid = ", ".join(("default", *update.allowed))
                        err_console.print(
                            f"[dim]Unsupported thinking level: {escape(update.level or '')} (available: {valid})[/]"
                        )
                    else:
                        err_console.print(f"[dim]thinking: {escape(update.level or '')}[/]")
            elif cmd_name == "resume":
                store = (
                    SessionStore(session.store.directory)
                    if session.store is not None
                    else SessionStore()
                )
                try:
                    loaded = (
                        store.load(cmd_args[0])
                        if cmd_args
                        else pick_session(store, session.cwd)
                    )
                except SessionError as exc:
                    err_console.print(f"[red]{escape(str(exc))}[/]")
                    continue
                if loaded is not None:
                    session, context_window = resume_loaded_session(loaded, session)
                    count = sum(1 for m in session.messages if m.get("role") != "system")
                    err_console.print(
                        f"[dim]resumed {escape(loaded.id)} · {count} messages[/]"
                    )
            elif cmd_name == "settings":
                if not cmd_args:
                    _repl_settings_picker(session)
                elif cmd_args[0].lower() == "permissions":
                    if len(cmd_args) < 2:
                        err_console.print(
                            f"[dim]permissions: {escape(session.permissions.mode)}[/]"
                        )
                    else:
                        parsed_mode = parse_permission_mode(cmd_args[1])
                        if parsed_mode is None:
                            err_console.print(
                                "[dim]Usage: /settings permissions ask|auto[/]"
                            )
                        else:
                            session.permissions.mode = parsed_mode
                            err_console.print(f"[dim]permissions: {parsed_mode}[/]")
                elif cmd_args[0].lower() == "theme":
                    err_console.print(
                        "[dim]Theme switching is available in the TUI (--tui).[/]"
                    )
                elif cmd_args[0].lower() == "logo":
                    err_console.print(
                        "[dim]Logo switching is available in the TUI (--tui).[/]"
                    )
                else:
                    err_console.print(
                        f"[dim]Unknown setting: {escape(cmd_args[0])} (available: permissions, theme, logo)[/]"
                    )
            else:
                err_console.print(f"[dim]Unknown command: /{escape(cmd_name)}[/]")
            continue

        err_console.print()
        streamed = False
        need_newline = False

        def on_delta(chunk: str) -> None:
            nonlocal streamed, need_newline
            streamed = True
            need_newline = True
            _stream_stdout(chunk)

        def on_event(event: AgentEvent) -> None:
            nonlocal need_newline
            log_event_stderr(event, newline_before=need_newline)
            need_newline = False

        expanded = expand_mentions(user_input, session.cwd)
        if expanded.attachments:
            labels = ", ".join(att.label for att in expanded.attachments)
            err_console.print(f"[dim]attached: {escape(labels)}[/]")

        try:
            await session.ask(
                expanded.llm_prompt,
                on_delta=on_delta,
                on_event=on_event,
                confirm_command=_repl_confirm,
            )
        except KeyboardInterrupt:
            if streamed:
                sys.stdout.write("\n")
                sys.stdout.flush()
            err_console.print("\n[dim]Cancelled.[/]")
            continue
        except APIError as exc:
            if streamed:
                sys.stdout.write("\n")
                sys.stdout.flush()
            err_console.print(f"[red]Error: {escape(str(exc))}[/]")
            continue

        sys.stdout.write("\n")
        sys.stdout.flush()
        if session.last_persist_error:
            err_console.print(
                f"[yellow]Warning: failed to save session: {escape(session.last_persist_error)}[/]"
            )
        if session.last_turn_usage.total_tokens:
            err_console.print(f"[dim]tokens: {session.last_turn_usage.total_tokens}[/]")
