"""Workspace file indexing, fuzzy matching, and @file mention expansion."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_INDEXED_FILES = 10_000
MAX_FILE_BYTES = 24_000
MAX_TOTAL_ATTACH_BYTES = 60_000
GIT_LS_TIMEOUT_SECONDS = 2.0

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "target",
})

_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".pdf",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".whl", ".pyc", ".pyo",
    ".so", ".dylib", ".dll", ".exe", ".bin", ".o", ".a", ".wasm",
    ".ttf", ".otf", ".woff", ".woff2", ".mp3", ".mp4", ".mov", ".wav",
    ".db", ".sqlite", ".sqlite3",
})

_LANG_BY_EXT = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "jsx",
    ".ts": "typescript", ".tsx": "tsx", ".go": "go", ".rs": "rust",
    ".java": "java", ".rb": "ruby", ".sh": "bash", ".zsh": "zsh",
    ".toml": "toml", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".md": "markdown", ".css": "css", ".tcss": "css", ".html": "html",
    ".sql": "sql", ".c": "c", ".h": "c", ".cpp": "cpp",
}

_ACTIVE_MENTION_RE = re.compile(r"(?:^|[\s(\[{\"'`,;])@([^\s@]*)$")
_SUBMIT_MENTION_RE = re.compile(r"(?:^|(?<=[\s(\[{\"'`,;]))@([^\s@,;)\]}\"']+)")
_LINE_RANGE_RE = re.compile(r"^(.*?):(\d+)(?:-(\d+))?$")


@dataclass(frozen=True)
class ActiveMention:
    row: int
    start_col: int
    end_col: int
    query: str


@dataclass(frozen=True)
class MentionItem:
    insert: str
    label: str


@dataclass(frozen=True)
class Attachment:
    label: str
    start_line: int | None
    end_line: int | None
    content: str
    language: str = ""
    truncated: bool = False


@dataclass(frozen=True)
class ExpandedPrompt:
    display_prompt: str
    llm_prompt: str
    attachments: tuple[Attachment, ...] = ()


def find_active_mention(line_text: str, row: int, col: int) -> ActiveMention | None:
    """Find an active @mention ending at col on the given line, ignoring emails."""
    prefix = line_text[:col]
    match = _ACTIVE_MENTION_RE.search(prefix)
    if match is None:
        return None
    query = match.group(1)
    start_col = col - len(query) - 1
    if start_col < 0 or prefix[start_col] != "@":
        return None
    return ActiveMention(row=row, start_col=start_col, end_col=col, query=query)


def fuzzy_score(query: str, candidate: str) -> int | None:
    """Return a higher-is-better fuzzy score if query matches candidate, else None."""
    if not query:
        return 0
    q, c_low = query.lower(), candidate.lower()
    positions: list[int] = []
    pos = 0
    for ch in q:
        idx = c_low.find(ch, pos)
        if idx == -1:
            return None
        positions.append(idx)
        pos = idx + 1

    score = 120 if c_low == q else (60 if c_low.startswith(q) else 0)
    for i, idx in enumerate(positions):
        prev = candidate[idx - 1] if idx > 0 else ""
        is_bound = idx == 0 or prev in "/_-. :#" or (prev.islower() and candidate[idx].isupper())
        score += 10 + (16 if is_bound else 0)
        score += (18 if i > 0 and idx == positions[i - 1] + 1 else 0) - min(idx, 20) // 4
    span = positions[-1] - positions[0] + 1
    return score - max(0, span - len(q)) - len(candidate) // 8


def _best_fuzzy(query: str, primary: str, secondary: str, bonus: int) -> int | None:
    s1, s2 = fuzzy_score(query, primary), fuzzy_score(query, secondary)
    if s1 is None and s2 is None:
        return None
    return max(s1 if s1 is not None else -10_000, (s2 + bonus) if s2 is not None else -10_000)


def _is_binary_path(path: Path) -> bool:
    return path.suffix.lower() in _BINARY_EXTENSIONS


def list_workspace_files(cwd: Path, max_files: int = MAX_INDEXED_FILES) -> list[str]:
    """List relative workspace files, preferring git ls-files to honor .gitignore."""
    root = cwd.resolve()
    try:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=GIT_LS_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        proc = None

    results: list[str] = []
    if proc is not None and proc.returncode == 0:
        seen: set[str] = set()
        for raw_entry in proc.stdout.split("\0"):
            rel = raw_entry.strip()
            if not rel or rel in seen:
                continue
            full = root / rel
            if _is_binary_path(full) or not full.is_file():
                continue
            seen.add(rel)
            results.append(rel)
            if len(results) >= max_files:
                break
        return sorted(results)

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        base = Path(dirpath)
        for name in sorted(filenames):
            full = base / name
            if _is_binary_path(full):
                continue
            try:
                results.append(full.relative_to(root).as_posix())
            except ValueError:
                continue
            if len(results) >= max_files:
                return results
    return results


def _extract_dirs(files: list[str]) -> list[str]:
    dirs: set[str] = set()
    for rel in files:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]) + "/")
    return sorted(dirs)


class MentionIndex:
    """Cached workspace file and directory index powering @file autocomplete."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()
        self._files: list[str] | None = None
        self._dirs: list[str] = []
        self._dir_set: set[str] = set()

    def refresh(self) -> None:
        self._files = None
        self._dirs = []
        self._dir_set = set()

    def files(self) -> list[str]:
        if self._files is None:
            self._files = list_workspace_files(self.cwd)
            self._dirs = _extract_dirs(self._files)
            self._dir_set = set(self._dirs)
        return self._files

    def search(self, query: str, *, limit: int = 12) -> list[MentionItem]:
        """Return ranked directory and file suggestions for the query after '@'."""
        files = self.files()
        candidates = [*self._dirs, *files]

        if not query:
            ranked = sorted(candidates, key=lambda p: (p.rstrip("/").count("/"), not p.endswith("/"), p))
            return [MentionItem(p, p) for p in ranked[:limit]]

        # Scope strictly inside a directory when the prefix before the last '/' is a known dir.
        scope = ""
        match_query = query
        if "/" in query:
            prefix, tail = query.rsplit("/", 1)
            dir_prefix = f"{prefix}/"
            if dir_prefix in self._dir_set:
                scope = dir_prefix
                match_query = tail
                candidates = [p for p in candidates if p.startswith(scope) and p != scope]

        if not match_query:
            ranked = sorted(candidates, key=lambda p: (p.rstrip("/").count("/"), not p.endswith("/"), p))
            return [MentionItem(p, p) for p in ranked[:limit]]

        scored: list[tuple[int, int, bool, str]] = []
        for path in candidates:
            is_dir = path.endswith("/")
            target = path[len(scope):] if scope else path
            base = target.rstrip("/").rsplit("/", 1)[-1]
            best = _best_fuzzy(match_query, target, base, 24)
            if best is not None:
                score = best + (10 if is_dir else 0)
                scored.append((-score, path.rstrip("/").count("/"), not is_dir, path))
        scored.sort()
        return [MentionItem(p, p) for _, _, _, p in scored[:limit]]


def _safe_resolve(root: Path, rel_path: str) -> Path | None:
    if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        return None
    try:
        resolved_root = root.resolve()
        candidate = (resolved_root / rel_path).resolve()
        candidate.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    return candidate


def _slice_attachment(
    target: Path,
    label: str,
    start_line: int | None,
    end_line: int | None,
    budget: int,
) -> Attachment | None:
    if _is_binary_path(target):
        return None
    try:
        raw = target.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:4096]:
        return None

    is_slice = start_line is not None and end_line is not None
    if is_slice:
        hit_cap = len(raw) > 512_000
        lines = raw[:512_000].decode("utf-8", errors="replace").splitlines()
        if not lines:
            snippet, s_line, e_line, truncated = "", 1, 1, hit_cap
        else:
            s_line = max(1, min(start_line, len(lines)))
            e_line = max(s_line, min(end_line, len(lines)))
            encoded = "\n".join(lines[s_line - 1 : e_line]).encode("utf-8")
            truncated = len(encoded) > budget or (hit_cap and end_line > len(lines))
            snippet = encoded[:budget].decode("utf-8", errors="replace")
    else:
        truncated = len(raw) > budget
        snippet = raw[:budget].decode("utf-8", errors="replace")
        count = snippet.count("\n") + (1 if snippet and not snippet.endswith("\n") else 0)
        s_line, e_line = (1, count) if count else (None, None)

    return Attachment(label, s_line, e_line, snippet, _LANG_BY_EXT.get(target.suffix.lower(), ""), truncated)


def _resolve_mention_token(token: str, cwd: Path, budget: int) -> Attachment | None:
    if budget <= 0:
        return None
    root = cwd.resolve()

    range_match = _LINE_RANGE_RE.match(token)
    if range_match:
        target = _safe_resolve(root, range_match.group(1))
        if target and target.is_file():
            rel = target.relative_to(root).as_posix()
            start = int(range_match.group(2))
            end = int(range_match.group(3) or start)
            label = f"{rel}:{start}-{end}" if end > start else f"{rel}:{start}"
            return _slice_attachment(target, label, start, end, budget)

    target = _safe_resolve(root, token)
    if target and target.is_file():
        return _slice_attachment(target, target.relative_to(root).as_posix(), None, None, budget)

    return None


def expand_mentions(
    prompt: str,
    cwd: Path,
    *,
    max_total_bytes: int = MAX_TOTAL_ATTACH_BYTES,
) -> ExpandedPrompt:
    """Resolve @file and @file:start-end mentions in prompt into attached context blocks."""
    if "@" not in prompt:
        return ExpandedPrompt(prompt, prompt)

    attachments: list[Attachment] = []
    seen_labels: set[str] = set()
    remaining = max_total_bytes

    for match in _SUBMIT_MENTION_RE.finditer(prompt):
        token = match.group(1)
        if not token:
            continue
        att = _resolve_mention_token(token, cwd, min(MAX_FILE_BYTES, remaining))
        if att is None or att.label in seen_labels:
            continue
        seen_labels.add(att.label)
        attachments.append(att)
        remaining -= len(att.content.encode("utf-8"))
        if remaining <= 0:
            break

    if not attachments:
        return ExpandedPrompt(prompt, prompt)

    blocks = ["<attached-context>"]
    for att in attachments:
        loc = (
            (f" (lines {att.start_line}-{att.end_line})" if att.end_line > att.start_line else f" (line {att.start_line})")
            if att.start_line is not None and att.end_line is not None
            else ""
        )
        body = att.content.rstrip("\n") + ("\n... [truncated]" if att.truncated else "")
        longest_fence = max((len(m.group(0)) for m in re.finditer(r"`+", body)), default=0)
        ticks = "`" * max(3, longest_fence + 1)
        fence = f"{ticks}{att.language}" if att.language else ticks
        blocks.extend((f"### {att.label}{loc}", f"{fence}\n{body}\n{ticks}"))
    blocks.append("</attached-context>")
    return ExpandedPrompt(prompt, f"{prompt}\n\n" + "\n\n".join(blocks), tuple(attachments))
