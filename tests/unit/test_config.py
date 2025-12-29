"""Tests for DebateConfig."""

import pytest
from multi_agent_debate import DebateConfig


class TestDebateConfig:
    """Tests for DebateConfig."""

    def test_default_config(self):
        """Test: Given no arguments, when created, then uses defaults."""
        config = DebateConfig()
        assert config.max_rounds == 3
        assert config.min_agents == 3
        assert config.consensus_threshold == 0.8
        assert config.confidence_threshold == 0.7
        assert config.enable_synthesis is True

    def test_custom_config(self):
        """Test: Given custom values, when created, then uses them."""
        config = DebateConfig(
            max_rounds=5,
            min_agents=5,
            consensus_threshold=0.9,
            enable_synthesis=False,
        )
        assert config.max_rounds == 5
        assert config.min_agents == 5
        assert config.consensus_threshold == 0.9
        assert config.enable_synthesis is False

    def test_should_trigger_debate_low_confidence(self):
        """Test: Given low confidence, when checked, then triggers."""
        config = DebateConfig(confidence_threshold=0.7)
        assert config.should_trigger_debate(0.5) is True

    def test_should_trigger_debate_high_confidence(self):
        """Test: Given high confidence, when checked, then no trigger."""
        config = DebateConfig(confidence_threshold=0.7)
        assert config.should_trigger_debate(0.9) is False

    def test_should_trigger_debate_at_threshold(self):
        """Test: Given at threshold, when checked, then no trigger."""
        config = DebateConfig(confidence_threshold=0.7)
        assert config.should_trigger_debate(0.7) is False

    def test_has_reached_consensus_above_threshold(self):
        """Test: Given above threshold, when checked, then consensus."""
        config = DebateConfig(consensus_threshold=0.8)
        assert config.has_reached_consensus(0.9) is True

    def test_has_reached_consensus_below_threshold(self):
        """Test: Given below threshold, when checked, then no consensus."""
        config = DebateConfig(consensus_threshold=0.8)
        assert config.has_reached_consensus(0.6) is False

    def test_get_temperature_for_role(self):
        """Test: Given role, when temperature requested, then correct."""
        config = DebateConfig(
            temperature_advocate=0.8,
            temperature_critic=0.3,
            temperature_synthesizer=0.5,
        )
        assert config.get_temperature_for_role("advocate") == 0.8
        assert config.get_temperature_for_role("critic") == 0.3
        assert config.get_temperature_for_role("synthesizer") == 0.5
        assert config.get_temperature_for_role("judge") == 0.2
        assert config.get_temperature_for_role("unknown") == 0.7

    def test_validate_valid_config(self):
        """Test: Given valid config, when validated, then no errors."""
        config = DebateConfig()
        errors = config.validate()
        assert errors == []

    def test_validate_invalid_max_rounds(self):
        """Test: Given invalid max_rounds, when validated, then error."""
        config = DebateConfig(max_rounds=0)
        errors = config.validate()
        assert "max_rounds must be at least 1" in errors

    def test_validate_invalid_min_agents(self):
        """Test: Given invalid min_agents, when validated, then error."""
        config = DebateConfig(min_agents=1)
        errors = config.validate()
        assert "min_agents must be at least 2" in errors

    def test_validate_invalid_agent_range(self):
        """Test: Given max < min agents, when validated, then error."""
        config = DebateConfig(min_agents=5, max_agents=3)
        errors = config.validate()
        assert "max_agents must be >= min_agents" in errors

    def test_validate_invalid_confidence_threshold(self):
        """Test: Given invalid threshold, when validated, then error."""
        config = DebateConfig(confidence_threshold=1.5)
        errors = config.validate()
        assert "confidence_threshold must be between 0.0 and 1.0" in errors

    def test_validate_invalid_consensus_threshold(self):
        """Test: Given invalid threshold, when validated, then error."""
        config = DebateConfig(consensus_threshold=-0.1)
        errors = config.validate()
        assert "consensus_threshold must be between 0.0 and 1.0" in errors
