"""Bayesian consensus calculation for Multi-Agent Debate.

Implements Bayesian updating for aggregating agent votes
and determining consensus probabilities.
"""

import logging
import math
from dataclasses import dataclass

from .config import DebateConfig
from .models import AgentVote, DebateRole

logger = logging.getLogger(__name__)


@dataclass
class ConsensusResult:
    """Result of Bayesian consensus calculation."""

    posterior: float
    """Posterior probability of the position being correct."""

    agreement_score: float
    """Level of agreement among agents (0.0-1.0)."""

    confidence_weighted_score: float
    """Agreement weighted by agent confidence levels."""

    dominant_position: str
    """The position with highest support."""

    vote_distribution: dict[str, int]
    """Distribution of votes across positions."""


class BayesianConsensus:
    """Calculates Bayesian consensus from agent votes.

    Uses Bayesian updating to aggregate multiple agent votes,
    accounting for agent confidence and role weights.
    """

    # Role weights for vote importance
    ROLE_WEIGHTS = {
        DebateRole.JUDGE: 1.5,
        DebateRole.SYNTHESIZER: 1.2,
        DebateRole.ADVOCATE: 1.0,
        DebateRole.CRITIC: 1.1,
    }

    def __init__(self, config: DebateConfig | None = None):
        """Initialize Bayesian consensus calculator.

        Args:
            config: Optional debate configuration.
        """
        self._config = config or DebateConfig()

    def calculate_posterior(
        self,
        votes: list[AgentVote],
        prior: float | None = None,
    ) -> float:
        """Calculate posterior probability using Bayesian updating.

        Uses simplified Bayesian updating where each vote provides
        evidence for or against the position.

        Args:
            votes: List of agent votes.
            prior: Prior probability (defaults to config.bayesian_prior).

        Returns:
            Posterior probability between 0.0 and 1.0.
        """
        if not votes:
            return prior if prior is not None else self._config.bayesian_prior

        current_prior = prior if prior is not None else self._config.bayesian_prior

        for vote in votes:
            # Get role weight
            role_weight = self.ROLE_WEIGHTS.get(vote.agent_role, 1.0)

            # Calculate likelihood based on confidence and role
            # High confidence vote = stronger evidence
            vote_strength = vote.confidence * role_weight

            # Simplified Bayesian update
            # P(H|E) = P(E|H) * P(H) / P(E)
            # Using confidence as likelihood ratio approximation
            if vote_strength > 0.5:
                # Evidence supports the position
                likelihood_ratio = 1 + (vote_strength - 0.5) * 2
                current_prior = current_prior * likelihood_ratio / (current_prior * likelihood_ratio + (1 - current_prior))
            elif vote_strength < 0.5:
                # Evidence against the position
                likelihood_ratio = 1 + (0.5 - vote_strength) * 2
                current_prior = current_prior / (current_prior + (1 - current_prior) * likelihood_ratio)

            # Clamp to valid probability range
            current_prior = max(0.001, min(0.999, current_prior))

        return current_prior

    def aggregate_votes(self, votes: list[AgentVote]) -> ConsensusResult:
        """Aggregate votes into consensus metrics.

        Args:
            votes: List of agent votes.

        Returns:
            ConsensusResult with aggregated metrics.
        """
        if not votes:
            return ConsensusResult(
                posterior=self._config.bayesian_prior,
                agreement_score=0.0,
                confidence_weighted_score=0.0,
                dominant_position="",
                vote_distribution={},
            )

        # Group votes by position
        position_votes: dict[str, list[AgentVote]] = {}
        for vote in votes:
            if vote.position not in position_votes:
                position_votes[vote.position] = []
            position_votes[vote.position].append(vote)

        # Calculate vote distribution
        vote_distribution = {pos: len(v) for pos, v in position_votes.items()}

        # Find dominant position
        dominant_position = max(vote_distribution.keys(), key=lambda k: vote_distribution[k])

        # Calculate agreement score (proportion voting for dominant position)
        agreement_score = vote_distribution[dominant_position] / len(votes)

        # Calculate confidence-weighted agreement
        total_weight = sum(v.confidence * self.ROLE_WEIGHTS.get(v.agent_role, 1.0) for v in votes)
        dominant_weight = sum(v.confidence * self.ROLE_WEIGHTS.get(v.agent_role, 1.0) for v in position_votes[dominant_position])
        confidence_weighted_score = dominant_weight / total_weight if total_weight > 0 else 0.0

        # Calculate posterior for dominant position
        dominant_votes = position_votes[dominant_position]
        posterior = self.calculate_posterior(dominant_votes)

        return ConsensusResult(
            posterior=posterior,
            agreement_score=agreement_score,
            confidence_weighted_score=confidence_weighted_score,
            dominant_position=dominant_position,
            vote_distribution=vote_distribution,
        )

    def has_reached_consensus(
        self,
        votes: list[AgentVote],
        threshold: float | None = None,
    ) -> tuple[bool, ConsensusResult]:
        """Check if votes have reached consensus.

        Args:
            votes: List of agent votes.
            threshold: Optional override for consensus threshold.

        Returns:
            Tuple of (consensus_reached, ConsensusResult).
        """
        result = self.aggregate_votes(votes)
        threshold = threshold if threshold is not None else self._config.consensus_threshold

        # Consensus requires both high agreement and high posterior
        consensus_reached = result.agreement_score >= threshold and result.posterior >= 0.6

        return consensus_reached, result

    def calculate_entropy(self, votes: list[AgentVote]) -> float:
        """Calculate Shannon entropy of vote distribution.

        Lower entropy = more agreement, higher entropy = more disagreement.

        Args:
            votes: List of agent votes.

        Returns:
            Entropy value (0 = perfect agreement, log(n) = max disagreement).
        """
        if not votes:
            return 0.0

        # Count votes per position
        position_counts: dict[str, int] = {}
        for vote in votes:
            position_counts[vote.position] = position_counts.get(vote.position, 0) + 1

        total = len(votes)
        entropy = 0.0

        for count in position_counts.values():
            if count > 0:
                prob = count / total
                entropy -= prob * math.log2(prob)

        return entropy

    def calculate_confidence_variance(self, votes: list[AgentVote]) -> float:
        """Calculate variance in agent confidence levels.

        High variance suggests agents have very different certainty levels.

        Args:
            votes: List of agent votes.

        Returns:
            Variance in confidence scores.
        """
        if len(votes) < 2:
            return 0.0

        confidences = [v.confidence for v in votes]
        mean = sum(confidences) / len(confidences)
        variance = sum((c - mean) ** 2 for c in confidences) / len(confidences)

        return variance
