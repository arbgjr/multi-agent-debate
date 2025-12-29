"""Data models for Multi-Agent Debate.

Defines enums, dataclasses, and structures for debate orchestration,
including roles, argument types, rounds, and results.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4


class DebateRole(Enum):
    """Roles that agents can assume in a debate."""

    ADVOCATE = "advocate"
    """Argues in favor of a position."""

    CRITIC = "critic"
    """Challenges and scrutinizes arguments."""

    SYNTHESIZER = "synthesizer"
    """Combines and reconciles different viewpoints."""

    JUDGE = "judge"
    """Evaluates arguments and determines outcomes."""


class ArgumentType(Enum):
    """Types of arguments in a debate."""

    CLAIM = "claim"
    """Initial assertion or position."""

    EVIDENCE = "evidence"
    """Supporting facts or data."""

    COUNTER = "counter"
    """Counter-argument against a claim."""

    REBUTTAL = "rebuttal"
    """Defense against a counter-argument."""

    CONCESSION = "concession"
    """Acknowledgment of opponent's valid point."""

    SYNTHESIS = "synthesis"
    """Combined viewpoint from multiple arguments."""


class DebateStatus(Enum):
    """Status of a debate session."""

    PENDING = "pending"
    """Debate not yet started."""

    IN_PROGRESS = "in_progress"
    """Debate currently running."""

    CONSENSUS_REACHED = "consensus_reached"
    """Agents reached consensus."""

    MAX_ROUNDS_REACHED = "max_rounds_reached"
    """Maximum rounds exhausted without consensus."""

    FAILED = "failed"
    """Debate failed due to error."""


@dataclass
class Argument:
    """Represents a single argument in a debate.

    Arguments form the building blocks of debate rounds,
    containing the text, type, author, and relationships.
    """

    argument_id: UUID = field(default_factory=uuid4)
    """Unique identifier for the argument."""

    text: str = ""
    """The argument content."""

    argument_type: ArgumentType = ArgumentType.CLAIM
    """Type of argument."""

    author_role: DebateRole = DebateRole.ADVOCATE
    """Role of the agent making this argument."""

    author_id: str = ""
    """Identifier of the agent author."""

    confidence: float = 0.5
    """Confidence level in this argument (0.0-1.0)."""

    parent_id: UUID | None = None
    """ID of the argument this responds to, if any."""

    evidence_refs: list[str] = field(default_factory=list)
    """References to supporting evidence."""

    created_at: datetime = field(default_factory=datetime.utcnow)
    """When this argument was created."""

    metadata: dict = field(default_factory=dict)
    """Additional metadata for the argument."""


@dataclass
class DebateRound:
    """Represents a single round of debate.

    Each round contains arguments from participating agents
    and tracks agreement metrics.
    """

    round_id: UUID = field(default_factory=uuid4)
    """Unique identifier for the round."""

    round_number: int = 0
    """Sequential round number (0-indexed)."""

    arguments: list[Argument] = field(default_factory=list)
    """Arguments made in this round."""

    agreement_score: float = 0.0
    """Level of agreement reached (0.0-1.0)."""

    started_at: datetime = field(default_factory=datetime.utcnow)
    """When this round started."""

    ended_at: datetime | None = None
    """When this round ended."""

    summary: str = ""
    """Summary of key points from this round."""


@dataclass
class DebateResult:
    """Final result of a debate session.

    Contains the consensus answer, confidence metrics,
    and full debate history.
    """

    result_id: UUID = field(default_factory=uuid4)
    """Unique identifier for the result."""

    query: str = ""
    """The original query that triggered the debate."""

    status: DebateStatus = DebateStatus.PENDING
    """Final status of the debate."""

    consensus_answer: str = ""
    """The agreed-upon answer, if consensus reached."""

    final_confidence: float = 0.0
    """Confidence in the final answer (0.0-1.0)."""

    rounds: list[DebateRound] = field(default_factory=list)
    """All debate rounds."""

    participating_agents: list[str] = field(default_factory=list)
    """IDs of agents that participated."""

    total_arguments: int = 0
    """Total number of arguments made."""

    started_at: datetime = field(default_factory=datetime.utcnow)
    """When the debate started."""

    ended_at: datetime | None = None
    """When the debate ended."""

    metadata: dict = field(default_factory=dict)
    """Additional metadata."""

    @property
    def duration_seconds(self) -> float | None:
        """Calculate debate duration in seconds."""
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at).total_seconds()

    @property
    def rounds_count(self) -> int:
        """Get the number of rounds."""
        return len(self.rounds)


@dataclass
class AgentVote:
    """Represents an agent's vote on a position.

    Used in Bayesian consensus calculation.
    """

    agent_id: str = ""
    """Identifier of the voting agent."""

    agent_role: DebateRole = DebateRole.ADVOCATE
    """Role of the voting agent."""

    position: str = ""
    """The position being voted on."""

    confidence: float = 0.5
    """Confidence in this vote (0.0-1.0)."""

    reasoning: str = ""
    """Brief reasoning for the vote."""
