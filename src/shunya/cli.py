"""CLI and interactive REPL entrypoint for shunya."""

from __future__ import annotations

import argparse
import asyncio
try:
    import readline  # noqa: F401 - enables line editing and history in input()
except ImportError:  # pragma: no cover - not available on Windows
    pass
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.markup import escape

from shunya.client import APIError, LLMClient, TokenUsage
from shunya.config import ConfigError, LLMConfig

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert coding assistant operating inside shunya, "
    "a coding agent harness."
)

err_console = Console(stderr=True, soft_wrap=True)


@dataclass
class AgentSession:
    """Holds conversation history and executes turns via LLMClient."""

    client: LLMClient
    model: str
    messages: list[dict[str, Any]] = field(
        default_factory=lambda: [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    )
    usage: TokenUsage = field(default_factory=TokenUsage)
    last_usage: TokenUsage = field(default_factory=TokenUsage)

    def reset(self) -> None:
        """Clear conversation history and token counters."""
        self.messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        self.usage = TokenUsage()
        self.last_usage = TokenUsage()

    async def ask(
        self,
        user_text: str,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        """Send one user turn; roll back the user message if the API call fails."""
        self.messages.append({"role": "user", "content": user_text})
        try:
            reply = await self.client.chat(
                messages=self.messages,
                model=self.model,
                on_delta=on_delta,
            )
        except BaseException:
            self.messages.pop()
            raise

        self.messages.append({"role": "assistant", "content": reply.content})
        self.last_usage = reply.usage
        self.usage = TokenUsage(
            prompt_tokens=self.usage.prompt_tokens + reply.usage.prompt_tokens,
            completion_tokens=self.usage.completion_tokens + reply.usage.completion_tokens,
            total_tokens=self.usage.total_tokens + reply.usage.total_tokens,
        )
        return reply.content


def _stream_stdout(chunk: str) -> None:
    sys.stdout.write(chunk)
    sys.stdout.flush()


async def run_headless(session: AgentSession, prompt: str) -> int:
    """Run one prompt non-interactively and write the final reply to stdout."""
    reply = await session.ask(prompt)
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

        def on_delta(chunk: str) -> None:
            nonlocal streamed
            streamed = True
            _stream_stdout(chunk)

        try:
            await session.ask(user_input, on_delta=on_delta)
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
        if session.usage.total_tokens:
            err_console.print(f"[dim]tokens: {session.usage.total_tokens}[/]")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="shunya",
        description="A minimal coding agent harness.",
    )
    parser.add_argument("-p", "--prompt", help="Run one prompt headlessly and exit.")
    parser.add_argument("-m", "--model", help="Override the Sarvam model name.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tui", action="store_true", help="Force the Textual TUI.")
    mode.add_argument("--repl", action="store_true", help="Force the plain REPL.")
    return parser


async def _amain(args: argparse.Namespace) -> int:
    try:
        config = LLMConfig.from_env(model=args.model)
    except ConfigError as exc:
        err_console.print(f"[red]Config error: {escape(str(exc))}[/]")
        return 2

    async with LLMClient(config) as client:
        session = AgentSession(client=client, model=config.model)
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

                return await run_tui(session)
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
