"""CLI entrypoint and headless runner for shunya."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rich.markup import escape

from shunya import __version__
from shunya.config import ConfigError, LLMConfig
from shunya.core.agent import AgentSession
from shunya.core.client import APIError, LLMClient
from shunya.core.commands import resolve_context_window
from shunya.core.mentions import expand_mentions
from shunya.core.models import load_model_catalog, resolve_reasoning_effort
from shunya.core.permissions import PermissionGate
from shunya.core.sessions import LoadedSession, SessionError, SessionStore
from shunya.repl import err_console, log_event_stderr, pick_session, run_repl


async def run_headless(session: AgentSession, prompt: str) -> int:
    """Run one prompt non-interactively and write the final reply to stdout."""
    expanded = expand_mentions(prompt, session.cwd)
    reply = await session.ask(expanded.llm_prompt, on_event=log_event_stderr)
    if session.last_persist_error:
        err_console.print(
            f"[yellow]Warning: failed to save session: {escape(session.last_persist_error)}[/]"
        )
    sys.stdout.write(reply)
    if not reply.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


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
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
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
                loaded = pick_session(lookup_store, cwd)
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
                resolved_window = resolve_context_window(resumed_model, catalog)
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
