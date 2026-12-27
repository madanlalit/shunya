"""CLI and interactive REPL entrypoint for shunya."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

try:
    import readline  # noqa: F401 - enables line editing and history in input()
except ImportError:  # pragma: no cover - not available on Windows
    pass
import sys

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
from shunya.core.client import APIError, LLMClient
from shunya.config import (
    ConfigError,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_REASONING_EFFORT_CHOICES,
    LLMConfig,
    delete_config_key,
    save_config_value,
)
from shunya.core.commands import (
    format_usage,
    parse_permission_mode,
    parse_slash_command,
)
from shunya.core.mentions import expand_mentions
from shunya.core.models import (
    load_model_catalog,
    resolve_reasoning_effort,
    save_model_cache,
    touch_model_cache,
)
from shunya.core.permissions import ApprovalDecision, ApprovalRequest, PermissionGate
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


def _log_event_stderr(event: AgentEvent, *, newline_before: bool = False) -> None:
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


def _pick_session(store: SessionStore, cwd: Path) -> LoadedSession | None:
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


async def run_headless(session: AgentSession, prompt: str) -> int:
    """Run one prompt non-interactively and write the final reply to stdout."""
    expanded = expand_mentions(prompt, session.cwd)
    reply = await session.ask(expanded.llm_prompt, on_event=_log_event_stderr)
    if session.last_persist_error:
        err_console.print(
            f"[yellow]Warning: failed to save session: {escape(session.last_persist_error)}[/]"
        )
    sys.stdout.write(reply)
    if not reply.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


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
                err_console.print(escape(format_usage(session, context_window)))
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
                        fetched, new_etag = await session.client.list_models(
                            etag=current.etag
                        )
                    except APIError as exc:
                        err_console.print(f"[red]Error: {escape(str(exc))}[/]")
                    else:
                        if fetched is None:
                            try:
                                touch_model_cache(etag=new_etag or current.etag)
                            except OSError:
                                pass
                            err_console.print(
                                f"[dim]models up to date ({len(current.models)})[/]"
                            )
                        else:
                            if fetched:
                                try:
                                    save_model_cache(fetched, etag=new_etag)
                                except OSError as exc:
                                    err_console.print(
                                        f"[yellow]Warning: failed to save model cache: {escape(str(exc))}[/]"
                                    )
                            merged = load_model_catalog().models
                            by_id = {m.id: m for m in merged}
                            info = by_id.get(session.model)
                            if info is not None and info.context_length:
                                context_window = info.context_length
                                session.context_window = info.context_length
                            err_console.print(f"[dim]refreshed {len(merged)} models[/]")
                else:
                    new_model = " ".join(cmd_args).strip()
                    switched = new_model != session.model
                    session.model = new_model
                    catalog = load_model_catalog().models
                    info = next((m for m in catalog if m.id == new_model), None)
                    context_window = (
                        info.context_length
                        if info is not None and info.context_length
                        else DEFAULT_CONTEXT_WINDOW
                    )
                    session.context_window = context_window
                    if switched:
                        session.reasoning_effort = None
                        try:
                            delete_config_key("reasoning_effort")
                        except ConfigError as exc:
                            err_console.print(f"[yellow]Warning: {escape(str(exc))}[/]")
                    err_console.print(
                        f"[dim]model: {escape(session.model)} ({context_window:,} ctx)[/]"
                    )
            elif cmd_name == "thinking":
                catalog = load_model_catalog().models
                info = next((m for m in catalog if m.id == session.model), None)
                if not cmd_args:
                    current = session.reasoning_effort or (
                        info.default_reasoning_effort if info is not None else None
                    ) or "default"
                    err_console.print(f"[dim]thinking: {escape(current)}[/]")
                else:
                    level = cmd_args[0].strip().lower()
                    if level == "default":
                        session.reasoning_effort = None
                        try:
                            delete_config_key("reasoning_effort")
                        except ConfigError as exc:
                            err_console.print(f"[yellow]Warning: {escape(str(exc))}[/]")
                        err_console.print("[dim]thinking: default[/]")
                    elif info is not None and not info.supports_reasoning:
                        err_console.print(
                            f"[dim]{escape(info.display_name or session.model)} does not support configurable thinking.[/]"
                        )
                    else:
                        allowed = (
                            info.reasoning_efforts
                            if info is not None
                            else DEFAULT_REASONING_EFFORT_CHOICES
                        )
                        if level not in allowed:
                            valid = ", ".join(("default", *allowed))
                            err_console.print(
                                f"[dim]Unsupported thinking level: {escape(level)} (available: {valid})[/]"
                            )
                        else:
                            session.reasoning_effort = level
                            try:
                                save_config_value("reasoning_effort", level)
                            except ConfigError as exc:
                                err_console.print(f"[yellow]Warning: {escape(str(exc))}[/]")
                            err_console.print(f"[dim]thinking: {level}[/]")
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
                        else _pick_session(store, session.cwd)
                    )
                except SessionError as exc:
                    err_console.print(f"[red]{escape(str(exc))}[/]")
                    continue
                if loaded is not None:
                    resumed_model = loaded.model or session.model
                    catalog = load_model_catalog().models
                    info = next((m for m in catalog if m.id == resumed_model), None)
                    context_window = (
                        info.context_length
                        if info is not None and info.context_length
                        else DEFAULT_CONTEXT_WINDOW
                    )
                    session = AgentSession.from_loaded(
                        loaded,
                        client=session.client,
                        model=resumed_model,
                        cwd=session.cwd,
                        tools_enabled=session.tools_enabled,
                        permissions=session.permissions,
                        max_turns=session.max_turns,
                        store=session.store,
                        context_window=context_window,
                        reasoning_effort=resolve_reasoning_effort(
                            info, session.reasoning_effort
                        ),
                    )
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
            _log_event_stderr(event, newline_before=need_newline)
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


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="shunya",
        description="A minimal coding agent harness.",
    )
    parser.add_argument("-p", "--prompt", help="Run one prompt headlessly and exit.")
    parser.add_argument("-m", "--model", help="Override the Sarvam model name.")
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve bash commands without prompting.",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Disable the bash tool (chat-only mode).",
    )
    parser.add_argument(
        "--max-turns",
        type=_positive_int,
        default=None,
        help="Optional cap on agent steps per user turn (default: unlimited).",
    )
    parser.add_argument(
        "--no-session",
        action="store_true",
        help="Do not save this session to ~/.shunya/sessions/.",
    )
    session_grp = parser.add_mutually_exclusive_group()
    session_grp.add_argument(
        "-c",
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Continue the latest session for the current directory.",
    )
    session_grp.add_argument(
        "-r",
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="SESSION",
        help="Resume a saved session by ID/path, or pick from recent sessions.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tui", action="store_true", help="Force the Textual TUI.")
    mode.add_argument("--repl", action="store_true", help="Force the plain REPL.")
    return parser


async def _amain(args: argparse.Namespace) -> int:
    try:
        config = LLMConfig.load(model=args.model)
    except ConfigError as exc:
        err_console.print(f"[red]Config error: {escape(str(exc))}[/]")
        return 2

    if args.yes:
        perm_mode = "auto"
    elif args.prompt is not None:
        perm_mode = "deny"
    else:
        perm_mode = "ask"

    cwd = Path.cwd()
    lookup_store = SessionStore()
    loaded: LoadedSession | None = None
    try:
        if args.continue_session:
            loaded = lookup_store.latest(cwd=cwd)
            if loaded is None:
                err_console.print(f"[red]No saved session found for {escape(str(cwd))}.[/]")
                return 2
        elif args.resume is not None:
            if args.resume == "":
                loaded = _pick_session(lookup_store, cwd)
                if loaded is None:
                    return 0
            else:
                loaded = lookup_store.load(args.resume)
    except SessionError as exc:
        err_console.print(f"[red]Session error: {escape(str(exc))}[/]")
        return 2

    active_store = None if args.no_session else lookup_store

    async with LLMClient(config) as client:
        catalog = load_model_catalog().models
        if loaded is not None:
            resumed_model = (
                config.model if args.model is not None else (loaded.model or config.model)
            )
            info = next((m for m in catalog if m.id == resumed_model), None)
            if args.model is None and loaded.model and loaded.model != config.model:
                resolved_window = (
                    info.context_length
                    if info is not None and info.context_length
                    else DEFAULT_CONTEXT_WINDOW
                )
            else:
                resolved_window = config.context_window
            session = AgentSession.from_loaded(
                loaded,
                client=client,
                model=config.model if args.model is not None else None,
                cwd=cwd,
                tools_enabled=not args.no_tools,
                permissions=PermissionGate(mode=perm_mode),
                max_turns=args.max_turns,
                store=active_store,
                context_window=resolved_window,
                reasoning_effort=resolve_reasoning_effort(info, config.reasoning_effort),
            )
        else:
            info = next((m for m in catalog if m.id == config.model), None)
            resolved_window = config.context_window
            session = AgentSession(
                client=client,
                model=config.model,
                cwd=cwd,
                tools_enabled=not args.no_tools,
                permissions=PermissionGate(mode=perm_mode),
                max_turns=args.max_turns,
                store=active_store,
                context_window=resolved_window,
                reasoning_effort=resolve_reasoning_effort(info, config.reasoning_effort),
            )
        try:
            if args.prompt is not None:
                return await run_headless(session, args.prompt)
            use_tui = args.tui or (
                not args.repl
                and sys.stdin.isatty()
                and sys.stdout.isatty()
            )
            if use_tui:
                from shunya.tui import run_tui

                return await run_tui(
                    session,
                    theme=config.theme,
                    logo=config.logo,
                    context_window=resolved_window,
                    resume_tool_meta=loaded.tool_meta if loaded is not None else None,
                    resume_reasoning=(
                        loaded.reasoning_by_index if loaded is not None else None
                    ),
                )
            return await run_repl(
                session,
                resumed_id=loaded.id if loaded is not None else None,
                context_window=resolved_window,
            )
        except APIError as exc:
            err_console.print(f"[red]Error: {escape(str(exc))}[/]")
            return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_amain(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
