"""Tests for BayesianConsensus."""

import pytest
from multi_agent_debate import (
    DebateConfig,
    DebateRole,
    AgentVote,
)
from multi_agent_debate.bayesian import BayesianConsensus


class TestBayesianConsensus:
    """Tests for BayesianConsensus."""

    def test_calculate_posterior_no_votes(self):
        """Test: Given no votes, when calculated, then returns prior."""
        consensus = BayesianConsensus()
        posterior = consensus.calculate_posterior([])
        assert posterior == 0.5  # Default prior

    def test_calculate_posterior_custom_prior(self):
        """Test: Given custom prior and no votes, then returns prior."""
        consensus = BayesianConsensus()
        posterior = consensus.calculate_posterior([], prior=0.7)
        assert posterior == 0.7

    def test_calculate_posterior_high_confidence_vote(self):
        """Test: Given high confidence vote, then increases posterior."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(
                agent_id="advocate-1",
                agent_role=DebateRole.ADVOCATE,
                position="Position A",
                confidence=0.9,
            )
        ]
        posterior = consensus.calculate_posterior(votes, prior=0.5)
        assert posterior > 0.5  # Should increase

    def test_calculate_posterior_low_confidence_vote(self):
        """Test: Given low confidence vote, then decreases posterior."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(
                agent_id="critic-1",
                agent_role=DebateRole.CRITIC,
                position="Position A",
                confidence=0.2,
            )
        ]
        posterior = consensus.calculate_posterior(votes, prior=0.5)
        assert posterior < 0.5  # Should decrease

    def test_aggregate_votes_empty(self):
        """Test: Given no votes, when aggregated, then default result."""
        consensus = BayesianConsensus()
        result = consensus.aggregate_votes([])
        assert result.posterior == 0.5
        assert result.agreement_score == 0.0
        assert result.dominant_position == ""

    def test_aggregate_votes_unanimous(self):
        """Test: Given unanimous votes, then high agreement."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(
                agent_id="advocate-1",
                agent_role=DebateRole.ADVOCATE,
                position="Use Redis",
                confidence=0.8,
            ),
            AgentVote(
                agent_id="critic-1",
                agent_role=DebateRole.CRITIC,
                position="Use Redis",
                confidence=0.7,
            ),
            AgentVote(
                agent_id="synthesizer-1",
                agent_role=DebateRole.SYNTHESIZER,
                position="Use Redis",
                confidence=0.9,
            ),
        ]
        result = consensus.aggregate_votes(votes)
        assert result.agreement_score == 1.0  # All same position
        assert result.dominant_position == "Use Redis"
        assert result.vote_distribution["Use Redis"] == 3

    def test_aggregate_votes_split(self):
        """Test: Given split votes, then lower agreement."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(
                agent_id="advocate-1",
                agent_role=DebateRole.ADVOCATE,
                position="Use Redis",
                confidence=0.8,
            ),
            AgentVote(
                agent_id="critic-1",
                agent_role=DebateRole.CRITIC,
                position="Use Memcached",
                confidence=0.7,
            ),
        ]
        result = consensus.aggregate_votes(votes)
        assert result.agreement_score == 0.5  # Split 50/50

    def test_has_reached_consensus_true(self):
        """Test: Given high agreement, then consensus reached."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(
                agent_id="advocate-1",
                agent_role=DebateRole.ADVOCATE,
                position="Position A",
                confidence=0.9,
            ),
            AgentVote(
                agent_id="critic-1",
                agent_role=DebateRole.CRITIC,
                position="Position A",
                confidence=0.85,
            ),
            AgentVote(
                agent_id="judge-1",
                agent_role=DebateRole.JUDGE,
                position="Position A",
                confidence=0.95,
            ),
        ]
        reached, result = consensus.has_reached_consensus(votes)
        assert reached is True
        assert result.agreement_score == 1.0

    def test_has_reached_consensus_false(self):
        """Test: Given low agreement, then no consensus."""
        config = DebateConfig(consensus_threshold=0.9)
        consensus = BayesianConsensus(config)
        votes = [
            AgentVote(
                agent_id="advocate-1",
                agent_role=DebateRole.ADVOCATE,
                position="Position A",
                confidence=0.6,
            ),
            AgentVote(
                agent_id="critic-1",
                agent_role=DebateRole.CRITIC,
                position="Position B",
                confidence=0.5,
            ),
        ]
        reached, result = consensus.has_reached_consensus(votes)
        assert reached is False

    def test_calculate_entropy_unanimous(self):
        """Test: Given unanimous votes, then entropy is 0."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(position="A"),
            AgentVote(position="A"),
            AgentVote(position="A"),
        ]
        entropy = consensus.calculate_entropy(votes)
        assert entropy == 0.0

    def test_calculate_entropy_split(self):
        """Test: Given split votes, then entropy is positive."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(position="A"),
            AgentVote(position="B"),
        ]
        entropy = consensus.calculate_entropy(votes)
        assert entropy == 1.0  # log2(2) = 1

    def test_calculate_confidence_variance(self):
        """Test: Given varied confidences, then variance calculated."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(confidence=0.9),
            AgentVote(confidence=0.1),
        ]
        variance = consensus.calculate_confidence_variance(votes)
        assert variance == 0.16  # ((0.9-0.5)^2 + (0.1-0.5)^2) / 2

    def test_calculate_confidence_variance_uniform(self):
        """Test: Given uniform confidences, then variance is 0."""
        consensus = BayesianConsensus()
        votes = [
            AgentVote(confidence=0.5),
            AgentVote(confidence=0.5),
            AgentVote(confidence=0.5),
        ]
        variance = consensus.calculate_confidence_variance(votes)
        assert variance == 0.0
