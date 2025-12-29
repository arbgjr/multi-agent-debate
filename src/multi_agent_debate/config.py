"""Configuration for Multi-Agent Debate.

Defines configurable parameters for debate orchestration,
consensus thresholds, and agent behavior.
"""

from dataclasses import dataclass


@dataclass
class DebateConfig:
    """Configuration for debate orchestration.

    Controls debate behavior including rounds, agents,
    thresholds, and synthesis options.
    """

    max_rounds: int = 3
    """Maximum number of debate rounds before forced conclusion."""

    min_agents: int = 3
    """Minimum number of agents required for debate."""

    max_agents: int = 7
    """Maximum number of agents allowed in debate."""

    confidence_threshold: float = 0.7
    """Minimum confidence to skip debate (high confidence = no debate needed)."""

    consensus_threshold: float = 0.8
    """Agreement level required to reach consensus."""

    bayesian_prior: float = 0.5
    """Prior probability for Bayesian consensus calculation."""

    enable_synthesis: bool = True
    """Whether to generate synthesis arguments."""

    enable_rebuttals: bool = True
    """Whether to allow rebuttal arguments."""

    temperature_advocate: float = 0.8
    """LLM temperature for advocate role (higher = more creative)."""

    temperature_critic: float = 0.3
    """LLM temperature for critic role (lower = more focused)."""

    temperature_synthesizer: float = 0.5
    """LLM temperature for synthesizer role."""

    max_argument_length: int = 500
    """Maximum length of individual arguments in tokens."""

    timeout_per_round: float = 30.0
    """Timeout in seconds for each round."""

    def should_trigger_debate(self, confidence: float) -> bool:
        """Determine if debate should be triggered based on confidence.

        Args:
            confidence: Current confidence level (0.0-1.0).

        Returns:
            True if debate should be triggered (low confidence).
        """
        return confidence < self.confidence_threshold

    def has_reached_consensus(self, agreement: float) -> bool:
        """Check if consensus threshold has been reached.

        Args:
            agreement: Current agreement level (0.0-1.0).

        Returns:
            True if consensus has been reached.
        """
        return agreement >= self.consensus_threshold

    def get_temperature_for_role(self, role: str) -> float:
        """Get appropriate temperature for a debate role.

        Args:
            role: The debate role name.

        Returns:
            Temperature setting for the role.
        """
        temperatures = {
            "advocate": self.temperature_advocate,
            "critic": self.temperature_critic,
            "synthesizer": self.temperature_synthesizer,
            "judge": 0.2,  # Judges should be highly deterministic
        }
        return temperatures.get(role, 0.7)

    def validate(self) -> list[str]:
        """Validate configuration values.

        Returns:
            List of validation error messages, empty if valid.
        """
        errors = []

        if self.max_rounds < 1:
            errors.append("max_rounds must be at least 1")

        if self.min_agents < 2:
            errors.append("min_agents must be at least 2")

        if self.max_agents < self.min_agents:
            errors.append("max_agents must be >= min_agents")

        if not 0.0 <= self.confidence_threshold <= 1.0:
            errors.append("confidence_threshold must be between 0.0 and 1.0")

        if not 0.0 <= self.consensus_threshold <= 1.0:
            errors.append("consensus_threshold must be between 0.0 and 1.0")

        if not 0.0 <= self.bayesian_prior <= 1.0:
            errors.append("bayesian_prior must be between 0.0 and 1.0")

        return errors
