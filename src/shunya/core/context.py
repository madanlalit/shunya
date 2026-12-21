"""Project context discovery and system prompt assembly for shunya."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

AGENTS_FILENAME = "AGENTS.md"
MAX_INSTRUCTION_BYTES = 16_384
MAX_STATUS_LINES = 30
GIT_TIMEOUT_SECONDS = 2.0


def find_workspace_root(cwd: Path) -> Path:
    """Walk upward from cwd looking for a .git directory or file."""
    resolved = cwd.resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return resolved


def load_instruction_files(
    cwd: Path,
    root: Path | None = None,
    max_bytes: int = MAX_INSTRUCTION_BYTES,
) -> list[tuple[Path, str]]:
    """Load AGENTS.md from workspace root (and cwd if distinct), deduplicated."""
    resolved_cwd = cwd.resolve()
    resolved_root = (root or find_workspace_root(resolved_cwd)).resolve()

    candidates: list[Path] = [resolved_root / AGENTS_FILENAME]
    if resolved_cwd != resolved_root:
        candidates.append(resolved_cwd / AGENTS_FILENAME)

    loaded: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        truncated = len(raw) > max_bytes
        if truncated:
            raw = raw[:max_bytes]
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        if truncated:
            text += f"\n\n[truncated to {max_bytes} bytes]"
        loaded.append((path, text))
    return loaded


def _run_git(args: list[str], cwd: Path, timeout: float) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def load_git_summary(cwd: Path, timeout: float = GIT_TIMEOUT_SECONDS) -> str | None:
    """Return a compact branch/status/log summary, or None outside a git repo."""
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd, timeout)
    if branch is None:
        return None

    parts = [f"Branch: {branch}"]

    status = _run_git(["status", "--short"], cwd, timeout)
    if status:
        lines = status.splitlines()
        if len(lines) > MAX_STATUS_LINES:
            extra = len(lines) - MAX_STATUS_LINES
            lines = lines[:MAX_STATUS_LINES] + [f"... ({extra} more)"]
        parts.append("Status:\n" + "\n".join(lines))
    else:
        parts.append("Status: clean")

    log = _run_git(["log", "-n", "3", "--oneline"], cwd, timeout)
    if log:
        parts.append("Recent commits:\n" + log)

    return "\n".join(parts)


def build_system_prompt(cwd: Path, *, tools_enabled: bool = True) -> str:
    """Build the system prompt with environment, instructions, and git context."""
    resolved_cwd = cwd.resolve()
    root = find_workspace_root(resolved_cwd)

    sections = [
        "You are an expert coding assistant operating inside shunya, "
        "a minimal coding agent harness.",
        (
            "Environment:\n"
            f"- OS: {platform.system()} {platform.release()}\n"
            f"- Working directory: {resolved_cwd}\n"
            f"- Workspace root: {root}"
        ),
    ]

    if tools_enabled:
        sections.append(
            "Tools:\n"
            "- You have a single tool: `bash`, which executes commands in the working directory.\n"
            "- Use `bash` to inspect files, search code, make targeted edits, and verify changes.\n"
            "- Read relevant files before editing them. Keep changes minimal and scoped to the request.\n"
            "- Quote file paths safely and keep command output focused so context stays compact.\n"
            "- Check exit codes and report errors or denied commands accurately instead of guessing."
        )

    for path, content in load_instruction_files(resolved_cwd, root):
        try:
            label = str(path.relative_to(root))
        except ValueError:
            label = str(path)
        sections.append(f"Project instructions ({label}):\n{content}")

    git_summary = load_git_summary(resolved_cwd)
    if git_summary:
        sections.append(f"Git context:\n{git_summary}")

    return "\n\n".join(sections)
