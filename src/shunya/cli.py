"""CLI and interactive REPL entrypoint for shunya."""

from __future__ import annotations

import argparse
import os
import readline  # noqa: F401 - enables line editing and history in input()
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shunya.client import APIError, LLMClient, TokenUsage
from shunya.config import ConfigError, LLMConfig

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert coding assistant operating inside shunya, "
    "a coding agent harness."
)


def _ansi(code: str, text: str) -> str:
    if os.getenv("NO_COLOR") or not sys.stderr.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


@dataclass
class AgentSession:
    """Holds conversation history and executes turns via LLMClient."""

    client: LLMClient
    model: str
    messages: list[dict[str, Any]] = field(
        default_factory=lambda: [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    )
    usage: TokenUsage = field(default_factory=TokenUsage)

    def ask(
        self,
        user_text: str,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        """Send one user turn; roll back the user message if the API call fails."""
        self.messages.append({"role": "user", "content": user_text})
        try:
            reply = self.client.chat(
                messages=self.messages,
                model=self.model,
                on_delta=on_delta,
            )
        except Exception:
            self.messages.pop()
            raise

        self.messages.append({"role": "assistant", "content": reply.content})
        self.usage = TokenUsage(
            prompt_tokens=self.usage.prompt_tokens + reply.usage.prompt_tokens,
            completion_tokens=self.usage.completion_tokens + reply.usage.completion_tokens,
            total_tokens=self.usage.total_tokens + reply.usage.total_tokens,
        )
        return reply.content


def _stream_stdout(chunk: str) -> None:
    sys.stdout.write(chunk)
    sys.stdout.flush()


def run_headless(session: AgentSession, prompt: str) -> int:
    """Run one prompt non-interactively and write the final reply to stdout."""
    reply = session.ask(prompt)
    sys.stdout.write(reply)
    if not reply.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


def run_repl(session: AgentSession) -> int:
    """Run the interactive terminal loop."""
    print(
        f"{_ansi('1;36', 'shunya')} · model={_ansi('32', session.model)} "
        f"(Ctrl+C or Ctrl+D to exit)",
        file=sys.stderr,
    )

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.", file=sys.stderr)
            return 0

        if not user_input:
            continue

        print(file=sys.stderr)
        try:
            session.ask(user_input, on_delta=_stream_stdout)
        except APIError as exc:
            print(_ansi("31", f"Error: {exc}"), file=sys.stderr)
            continue

        sys.stdout.write("\n")
        sys.stdout.flush()
        if session.usage.total_tokens:
            print(_ansi("2", f"tokens: {session.usage.total_tokens}"), file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="shunya",
        description="A minimal coding agent harness.",
    )
    parser.add_argument("-p", "--prompt", help="Run one prompt headlessly and exit.")
    parser.add_argument("-m", "--model", help="Override the Sarvam model name.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)

    try:
        config = LLMConfig.from_env(model=args.model)
    except ConfigError as exc:
        print(_ansi("31", f"Config error: {exc}"), file=sys.stderr)
        return 2

    with LLMClient(config) as client:
        session = AgentSession(client=client, model=config.model)
        try:
            if args.prompt:
                return run_headless(session, args.prompt)
            return run_repl(session)
        except APIError as exc:
            print(_ansi("31", f"Error: {exc}"), file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
