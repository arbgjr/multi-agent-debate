"""Tests for Multi-Agent Debate models."""

import pytest
from datetime import datetime, timedelta
from multi_agent_debate import (
    Argument,
    ArgumentType,
    DebateRole,
    DebateRound,
    DebateResult,
    DebateStatus,
    AgentVote,
)


class TestArgumentType:
    """Tests for ArgumentType enum."""

    def test_values(self):
        """Test: Given enum, when accessed, then has expected values."""
        assert ArgumentType.CLAIM.value == "claim"
        assert ArgumentType.EVIDENCE.value == "evidence"
        assert ArgumentType.COUNTER.value == "counter"
        assert ArgumentType.REBUTTAL.value == "rebuttal"
        assert ArgumentType.CONCESSION.value == "concession"
        assert ArgumentType.SYNTHESIS.value == "synthesis"


class TestDebateRole:
    """Tests for DebateRole enum."""

    def test_values(self):
        """Test: Given enum, when accessed, then has expected values."""
        assert DebateRole.ADVOCATE.value == "advocate"
        assert DebateRole.CRITIC.value == "critic"
        assert DebateRole.SYNTHESIZER.value == "synthesizer"
        assert DebateRole.JUDGE.value == "judge"


class TestArgument:
    """Tests for Argument dataclass."""

    def test_default_creation(self):
        """Test: Given no args, when created, then has defaults."""
        arg = Argument()
        assert arg.text == ""
        assert arg.argument_type == ArgumentType.CLAIM
        assert arg.author_role == DebateRole.ADVOCATE
        assert arg.confidence == 0.5
        assert arg.parent_id is None

    def test_custom_creation(self):
        """Test: Given custom values, when created, then uses them."""
        arg = Argument(
            text="Test argument",
            argument_type=ArgumentType.COUNTER,
            author_role=DebateRole.CRITIC,
            author_id="critic-1",
            confidence=0.8,
        )
        assert arg.text == "Test argument"
        assert arg.argument_type == ArgumentType.COUNTER
        assert arg.author_role == DebateRole.CRITIC
        assert arg.author_id == "critic-1"
        assert arg.confidence == 0.8


class TestDebateRound:
    """Tests for DebateRound dataclass."""

    def test_default_creation(self):
        """Test: Given no args, when created, then has defaults."""
        round = DebateRound()
        assert round.round_number == 0
        assert round.arguments == []
        assert round.agreement_score == 0.0

    def test_with_arguments(self):
        """Test: Given arguments, when created, then stores them."""
        args = [
            Argument(text="Claim 1"),
            Argument(text="Counter 1", argument_type=ArgumentType.COUNTER),
        ]
        round = DebateRound(round_number=1, arguments=args)
        assert round.round_number == 1
        assert len(round.arguments) == 2


class TestDebateResult:
    """Tests for DebateResult dataclass."""

    def test_default_creation(self):
        """Test: Given no args, when created, then has defaults."""
        result = DebateResult()
        assert result.status == DebateStatus.PENDING
        assert result.consensus_answer == ""
        assert result.final_confidence == 0.0
        assert result.rounds == []

    def test_rounds_count(self):
        """Test: Given rounds, when accessed, then returns count."""
        result = DebateResult(
            rounds=[DebateRound(), DebateRound(), DebateRound()]
        )
        assert result.rounds_count == 3

    def test_duration_not_ended(self):
        """Test: Given not ended, when duration accessed, then None."""
        result = DebateResult()
        assert result.duration_seconds is None

    def test_duration_ended(self):
        """Test: Given ended, when duration accessed, then calculates."""
        start = datetime.utcnow()
        end = start + timedelta(seconds=30)
        result = DebateResult(started_at=start, ended_at=end)
        assert result.duration_seconds == 30.0


class TestAgentVote:
    """Tests for AgentVote dataclass."""

    def test_default_creation(self):
        """Test: Given no args, when created, then has defaults."""
        vote = AgentVote()
        assert vote.agent_id == ""
        assert vote.agent_role == DebateRole.ADVOCATE
        assert vote.confidence == 0.5

    def test_custom_creation(self):
        """Test: Given custom values, when created, then uses them."""
        vote = AgentVote(
            agent_id="critic-1",
            agent_role=DebateRole.CRITIC,
            position="Use Memcached",
            confidence=0.9,
            reasoning="Better performance",
        )
        assert vote.agent_id == "critic-1"
        assert vote.agent_role == DebateRole.CRITIC
        assert vote.position == "Use Memcached"
        assert vote.confidence == 0.9
