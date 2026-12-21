"""Permission gating for bash command execution."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PermissionMode = Literal["ask", "auto", "deny"]
ApprovalDecision = Literal["allow_once", "allow_session", "deny"]

DENIAL_NON_INTERACTIVE = (
    "Execution denied (non-interactive mode; re-run with --yes to allow bash commands)."
)
DENIAL_BY_USER = "Command denied by user."


@dataclass(frozen=True)
class ApprovalRequest:
    """Details presented to the user before running a bash command."""

    command: str
    cwd: Path


ApprovalCallback = Callable[[ApprovalRequest], Awaitable[ApprovalDecision]]


class PermissionGate:
    """Controls whether bash commands run automatically, prompt, or are denied."""

    def __init__(self, mode: PermissionMode = "ask") -> None:
        self.mode: PermissionMode = mode
        self._allow_all_session = False

    def reset(self) -> None:
        """Clear any session-level approval granted earlier."""
        self._allow_all_session = False

    async def authorize(
        self,
        command: str,
        cwd: Path,
        prompt_fn: ApprovalCallback | None = None,
    ) -> tuple[bool, str | None]:
        """Return (allowed, denial_reason) for the requested command."""
        if self.mode == "auto" or self._allow_all_session:
            return True, None
        if self.mode == "deny" or prompt_fn is None:
            return False, DENIAL_NON_INTERACTIVE

        decision = await prompt_fn(ApprovalRequest(command=command, cwd=cwd))
        if decision == "allow_once":
            return True, None
        if decision == "allow_session":
            self._allow_all_session = True
            return True, None
        return False, DENIAL_BY_USER
