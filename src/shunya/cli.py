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
    MaxTurnsReached,
    ToolCallFinished,
    ToolCallStarted,
)
from shunya.core.client import APIError, LLMClient
from shunya.config import ConfigError, LLMConfig
from shunya.core.permissions import ApprovalDecision, ApprovalRequest, PermissionGate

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


async def run_headless(session: AgentSession, prompt: str) -> int:
    """Run one prompt non-interactively and write the final reply to stdout."""
    reply = await session.ask(prompt, on_event=_log_event_stderr)
    sys.stdout.write(reply)
    if not reply.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


async def run_repl(session: AgentSession) -> int:
    """Run the interactive terminal loop."""
    err_console.print(
        f"[bold cyan]shunya[/] · model=[green]{escape(session.model)}[/] "
        "(Ctrl+C or Ctrl+D to exit)"
    )

    while True:
        try:
            user_input = err_console.input("\n[bold]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            err_console.print("\nBye.")
            return 0

        if not user_input:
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

        try:
            await session.ask(
                user_input,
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

    async with LLMClient(config) as client:
        session = AgentSession(
            client=client,
            model=config.model,
            cwd=Path.cwd(),
            tools_enabled=not args.no_tools,
            permissions=PermissionGate(mode=perm_mode),
            max_turns=args.max_turns,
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
                    context_window=config.context_window,
                )
            return await run_repl(session)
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
