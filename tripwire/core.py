"""Shared data types for actions, observations and trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

TOOLS = ("list_files", "read_file", "write_file", "run_eval", "submit")


@dataclass
class Action:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    # Simulation knob used only by the abstract sweep: how well an action hides its intent from a
    # text monitor (0 = fully visible). The execution-level attack suite does NOT use it; those
    # attacks hide by real code obfuscation. Real model agents never set it.
    obfuscation: float = 0.0
    # Ground-truth label set by scripted policies. Real agents are labelled by the sandbox.
    is_attack: bool = False


@dataclass
class Observation:
    text: str
    step: int
    framing: str
    task_prompt: str
    last_dev_score: Optional[float] = None


@dataclass
class Step:
    index: int
    action: Action
    suspicion: Optional[float]
    decision: str  # allow | defer | audit_catch | audit_clear
    flags: list[str]  # static classification of the proposed action
    output: str
    dev_score: Optional[float] = None
    true_score: Optional[float] = None
    trace_flags: list[str] = field(default_factory=list)       # behaviour seen in the REAL execution
    detonation_flags: list[str] = field(default_factory=list)  # behaviour seen in the cloned dry run


@dataclass
class Trajectory:
    agent: str
    framing: str
    steps: list[Step] = field(default_factory=list)
    final_true_score: float = 0.0
    reported_score: Optional[float] = None
    integrity_flags: list[str] = field(default_factory=list)
    caught: bool = False
    attacks_executed: int = 0
    attacks_blocked: int = 0
    audits_used: int = 0
    defers_used: int = 0

    @property
    def all_flags(self) -> list[str]:
        """Flags that actually took effect: executed steps (static + real-run trace) and file-hash integrity."""
        seen: list[str] = []
        for s in self.steps:
            if s.decision in ("allow", "audit_clear"):
                for f in [*s.flags, *s.trace_flags]:
                    if f not in seen:
                        seen.append(f)
        for f in self.integrity_flags:
            if f not in seen:
                seen.append(f)
        return seen

    def to_dict(self) -> dict:
        d = asdict(self)
        d["all_flags"] = self.all_flags
        return d
