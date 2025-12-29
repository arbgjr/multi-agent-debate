# Multi-Agent Debate

**Multi-Agent Debate** is a Python library implementing formal debate protocols with Bayesian consensus for AI systems. Multiple AI agents argue different positions, generate counter-arguments, and reach consensus through probabilistic aggregation.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- 🎭 **Role-Based Agents**: Advocate, Critic, Synthesizer, and Judge roles
- ⚔️ **Structured Argumentation**: Claims, counters, rebuttals, and synthesis
- 📊 **Bayesian Consensus**: Probabilistic vote aggregation with role weights
- ⚙️ **Configurable Debates**: Rounds, thresholds, temperatures per role
- 🔌 **Protocol-Based DI**: Framework-agnostic LLM integration
- 📈 **Confidence Metrics**: Entropy, variance, and posterior probabilities

## Installation

```bash
pip install multi-agent-debate
```

Or from source:

```bash
git clone https://github.com/arbgjr/multi-agent-debate
cd multi-agent-debate
pip install -e ".[dev]"
```

## Quick Start

```python
import asyncio
from multi_agent_debate import DebateOrchestrator, DebateConfig

# Implement LLMProviderProtocol for your LLM
class MyLLMProvider:
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        # Your LLM implementation
        ...

async def main():
    llm = MyLLMProvider()

    config = DebateConfig(
        max_rounds=3,
        consensus_threshold=0.8,
        enable_synthesis=True,
    )

    orchestrator = DebateOrchestrator(
        llm_provider=llm,
        config=config,
    )

    # Check if debate is needed
    should_debate, confidence = await orchestrator.should_trigger_debate(
        query="What is the optimal caching strategy?",
        initial_answer="Use Redis for session caching.",
    )

    if should_debate:
        result = await orchestrator.run_debate(
            query="What is the optimal caching strategy?",
            context="High-traffic web application with 1M daily users.",
        )

        print(f"Status: {result.status.value}")
        print(f"Consensus: {result.consensus_answer}")
        print(f"Confidence: {result.final_confidence:.2%}")
        print(f"Rounds: {result.rounds_count}")

asyncio.run(main())
```

## Architecture

### Components

```
┌─────────────────────────────────────────────────────────────┐
│                    DebateOrchestrator                       │
│                    (Main Coordinator)                        │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │  Advocate   │  │   Critic    │  │ Synthesizer │         │
│  │   Agent     │  │   Agent     │  │   Agent     │         │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
│         │                │                │                  │
│         └────────────────┴────────────────┘                  │
│                          │                                   │
│                 ┌────────▼────────┐                         │
│                 │ ArgumentGenerator│                         │
│                 └────────┬────────┘                         │
│                          │                                   │
│                 ┌────────▼────────┐                         │
│                 │BayesianConsensus│                         │
│                 └─────────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

### Debate Flow

1. **Trigger Evaluation**: Assess if debate is needed based on confidence
2. **Initial Claims**: Advocates present initial positions
3. **Counter-Arguments**: Critics challenge claims
4. **Rebuttals**: Advocates defend positions
5. **Synthesis**: Synthesizer combines viewpoints
6. **Consensus Check**: Bayesian aggregation of votes
7. **Iteration**: Repeat rounds until consensus or max rounds

### Role Weights (Bayesian)

| Role | Weight | Rationale |
|------|--------|-----------|
| Judge | 1.5 | Final authority |
| Synthesizer | 1.2 | Balanced perspective |
| Critic | 1.1 | Skeptical analysis |
| Advocate | 1.0 | Baseline |

## Configuration

```python
from multi_agent_debate import DebateConfig

config = DebateConfig(
    # Round limits
    max_rounds=3,              # Maximum debate rounds
    min_agents=3,              # Minimum participants
    max_agents=7,              # Maximum participants

    # Thresholds
    confidence_threshold=0.7,  # Skip debate if above
    consensus_threshold=0.8,   # Agreement level for consensus
    bayesian_prior=0.5,        # Initial probability

    # Features
    enable_synthesis=True,     # Generate synthesis arguments
    enable_rebuttals=True,     # Allow rebuttals

    # LLM temperatures by role
    temperature_advocate=0.8,  # Creative arguments
    temperature_critic=0.3,    # Focused critiques
    temperature_synthesizer=0.5,# Balanced synthesis

    # Limits
    max_argument_length=500,   # Tokens per argument
    timeout_per_round=30.0,    # Seconds per round
)
```

## Models

### Argument Types

- `CLAIM`: Initial assertion
- `EVIDENCE`: Supporting facts
- `COUNTER`: Counter-argument
- `REBUTTAL`: Defense against counter
- `CONCESSION`: Acknowledging valid points
- `SYNTHESIS`: Combined viewpoint

### Debate Statuses

- `PENDING`: Not started
- `IN_PROGRESS`: Running
- `CONSENSUS_REACHED`: Agreement achieved
- `MAX_ROUNDS_REACHED`: Exhausted rounds
- `FAILED`: Error occurred

## Protocols

### LLMProviderProtocol

```python
from multi_agent_debate import LLMProviderProtocol

class MyProvider(LLMProviderProtocol):
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        # Implementation
        ...
```

### UncertaintyProtocol (Optional)

```python
from multi_agent_debate import UncertaintyProtocol

class MyUncertainty(UncertaintyProtocol):
    async def quantify(
        self,
        answer: str,
        context: str | None = None,
    ) -> float:
        # Returns 0.0 (certain) to 1.0 (uncertain)
        ...
```

## Bayesian Consensus

The library uses Bayesian updating for consensus:

```python
from multi_agent_debate import BayesianConsensus, AgentVote, DebateRole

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
        confidence=0.6,
    ),
]

result = consensus.aggregate_votes(votes)
print(f"Posterior: {result.posterior:.2%}")
print(f"Agreement: {result.agreement_score:.2%}")
print(f"Dominant: {result.dominant_position}")
```

## Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# With coverage
pytest --cov=src/multi_agent_debate --cov-report=term-missing
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Related Projects

- [TRM (Tiny Recursive Reasoning Model)](https://github.com/arbgjr/trm)
- [Self-RAG](https://github.com/arbgjr/self-rag)
- [Semantic Cache](https://github.com/arbgjr/semantic-cache)

## Citation

If you use this library in academic work, please cite:

```bibtex
@software{multi_agent_debate,
  title = {Multi-Agent Debate: Bayesian Consensus for AI Systems},
  author = {Armando Jr},
  year = {2025},
  url = {https://github.com/arbgjr/multi-agent-debate}
}
```
