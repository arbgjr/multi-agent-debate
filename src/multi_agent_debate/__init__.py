"""Multi-Agent Debate - Formal debate protocol with Bayesian consensus for AI systems.

This package implements a multi-agent debate system where multiple AI agents
argue different positions, generate counter-arguments, and reach consensus
through Bayesian aggregation.

Key Components:
    - DebateOrchestrator: Main coordinator for debate sessions
    - ArgumentGenerator: Generates role-specific arguments
    - BayesianConsensus: Aggregates votes using Bayesian methods
    - DebateConfig: Configuration for debate parameters

Example:
    ```python
    from multi_agent_debate import DebateOrchestrator, DebateConfig

    # Your LLM provider implementing LLMProviderProtocol
    llm = YourLLMProvider()

    config = DebateConfig(
        max_rounds=3,
        consensus_threshold=0.8,
    )

    orchestrator = DebateOrchestrator(
        llm_provider=llm,
        config=config,
    )

    # Run debate
    result = await orchestrator.run_debate(
        query="What is the best approach for X?",
        context="Relevant context here...",
    )

    print(f"Consensus: {result.consensus_answer}")
    print(f"Confidence: {result.final_confidence:.2%}")
    ```

Protocols:
    - LLMProviderProtocol: Interface for LLM integration
    - UncertaintyProtocol: Interface for uncertainty quantification
    - EmbeddingServiceProtocol: Interface for embedding services
"""

from .argument import ArgumentGenerator
from .bayesian import BayesianConsensus, ConsensusResult
from .config import DebateConfig
from .models import (
    AgentVote,
    Argument,
    ArgumentType,
    DebateResult,
    DebateRole,
    DebateRound,
    DebateStatus,
)
from .orchestrator import DebateOrchestrator
from .protocols import (
    EmbeddingServiceProtocol,
    LLMProviderProtocol,
    UncertaintyProtocol,
)

__version__ = "0.1.0"

__all__ = [
    # Main orchestrator
    "DebateOrchestrator",
    # Configuration
    "DebateConfig",
    # Generators and calculators
    "ArgumentGenerator",
    "BayesianConsensus",
    "ConsensusResult",
    # Models
    "Argument",
    "ArgumentType",
    "DebateRole",
    "DebateRound",
    "DebateResult",
    "DebateStatus",
    "AgentVote",
    # Protocols
    "LLMProviderProtocol",
    "UncertaintyProtocol",
    "EmbeddingServiceProtocol",
]
