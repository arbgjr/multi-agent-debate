"""Debate orchestration for Multi-Agent Debate.

Main orchestrator that coordinates debate rounds, manages agents,
and determines consensus using Bayesian methods.
"""

import asyncio
import logging
from datetime import datetime
from uuid import uuid4

from .argument import ArgumentGenerator
from .bayesian import BayesianConsensus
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
from .protocols import LLMProviderProtocol, UncertaintyProtocol

logger = logging.getLogger(__name__)


class DebateOrchestrator:
    """Orchestrates multi-agent debates.

    Manages the full debate lifecycle including:
    - Determining if debate is needed based on confidence
    - Running debate rounds with multiple agents
    - Calculating Bayesian consensus
    - Generating final synthesized answers
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: DebateConfig | None = None,
        uncertainty_service: UncertaintyProtocol | None = None,
    ):
        """Initialize the debate orchestrator.

        Args:
            llm_provider: LLM provider for agent responses.
            config: Optional debate configuration.
            uncertainty_service: Optional uncertainty quantification service.
        """
        self._llm = llm_provider
        self._config = config or DebateConfig()
        self._uncertainty = uncertainty_service
        self._argument_generator = ArgumentGenerator(llm_provider, self._config)
        self._bayesian = BayesianConsensus(self._config)

    async def should_trigger_debate(
        self,
        query: str,
        initial_answer: str,
    ) -> tuple[bool, float]:
        """Determine if debate should be triggered.

        Args:
            query: The original query.
            initial_answer: Initial answer to evaluate.

        Returns:
            Tuple of (should_trigger, confidence_score).
        """
        # If we have an uncertainty service, use it
        if self._uncertainty:
            uncertainty = await self._uncertainty.quantify(initial_answer, query)
            confidence = 1.0 - uncertainty
        else:
            # Use LLM to estimate confidence
            confidence = await self._estimate_confidence(query, initial_answer)

        should_trigger = self._config.should_trigger_debate(confidence)

        logger.info(
            f"Debate trigger evaluation: confidence={confidence:.2f}, "
            f"threshold={self._config.confidence_threshold}, "
            f"trigger={should_trigger}"
        )

        return should_trigger, confidence

    async def _estimate_confidence(
        self,
        query: str,
        answer: str,
    ) -> float:
        """Estimate confidence in an answer using LLM.

        Args:
            query: The original query.
            answer: The answer to evaluate.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        system_prompt = """You are evaluating the confidence level of an answer.
Consider:
- How definitive vs hedging is the language?
- How well does it address the question?
- Are there qualifications or uncertainties expressed?

Respond with ONLY a number between 0 and 100 representing confidence."""

        user_prompt = f"""Question: {query}

Answer: {answer}

Confidence score (0-100):"""

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=10,
        )

        try:
            score_text = "".join(c for c in response if c.isdigit())
            if score_text:
                score = int(score_text)
                return min(100, max(0, score)) / 100.0
        except ValueError:
            logger.warning(f"Failed to parse confidence: {response}")

        return 0.5  # Default to uncertain

    async def run_debate(
        self,
        query: str,
        context: str | None = None,
        initial_answer: str | None = None,
    ) -> DebateResult:
        """Run a full debate session.

        Args:
            query: The query to debate.
            context: Optional context information.
            initial_answer: Optional initial answer to challenge.

        Returns:
            DebateResult with consensus answer and metadata.
        """
        result = DebateResult(
            query=query,
            status=DebateStatus.IN_PROGRESS,
            started_at=datetime.utcnow(),
        )

        # Define participating agents
        agents = [
            ("advocate-1", DebateRole.ADVOCATE),
            ("critic-1", DebateRole.CRITIC),
            ("advocate-2", DebateRole.ADVOCATE),
        ]
        if self._config.enable_synthesis:
            agents.append(("synthesizer-1", DebateRole.SYNTHESIZER))

        result.participating_agents = [a[0] for a in agents]

        try:
            all_arguments: list[Argument] = []
            votes: list[AgentVote] = []

            for round_num in range(self._config.max_rounds):
                logger.info(f"Starting debate round {round_num + 1}/{self._config.max_rounds}")

                round_result = await self._run_round(
                    round_num=round_num,
                    query=query,
                    context=context,
                    previous_arguments=all_arguments,
                    initial_answer=initial_answer if round_num == 0 else None,
                )

                result.rounds.append(round_result)
                all_arguments.extend(round_result.arguments)

                # Collect votes from this round
                round_votes = self._collect_votes_from_round(round_result, query)
                votes.extend(round_votes)

                # Check for consensus
                has_consensus, consensus_result = self._bayesian.has_reached_consensus(votes)

                if has_consensus:
                    result.status = DebateStatus.CONSENSUS_REACHED
                    result.final_confidence = consensus_result.posterior
                    break

            # Generate final answer
            if result.status == DebateStatus.IN_PROGRESS:
                result.status = DebateStatus.MAX_ROUNDS_REACHED
                consensus_result = self._bayesian.aggregate_votes(votes)
                result.final_confidence = consensus_result.posterior

            # Synthesize final answer
            result.consensus_answer = await self._synthesize_final_answer(
                query=query,
                arguments=all_arguments,
                consensus_result=consensus_result if "consensus_result" in dir() else None,
            )

            result.total_arguments = len(all_arguments)

        except Exception as e:
            logger.error(f"Debate failed: {e}")
            result.status = DebateStatus.FAILED
            result.metadata["error"] = str(e)

        result.ended_at = datetime.utcnow()
        return result

    async def _run_round(
        self,
        round_num: int,
        query: str,
        context: str | None,
        previous_arguments: list[Argument],
        initial_answer: str | None = None,
    ) -> DebateRound:
        """Run a single debate round.

        Args:
            round_num: Current round number.
            query: The query being debated.
            context: Optional context.
            previous_arguments: Arguments from previous rounds.
            initial_answer: Optional initial answer (first round only).

        Returns:
            DebateRound with arguments from this round.
        """
        debate_round = DebateRound(
            round_number=round_num,
            started_at=datetime.utcnow(),
        )

        # First round: generate initial claims
        if round_num == 0:
            # Advocate 1 - with or without initial answer
            if initial_answer:
                claim1 = Argument(
                    text=initial_answer,
                    argument_type=ArgumentType.CLAIM,
                    author_role=DebateRole.ADVOCATE,
                    author_id="advocate-1",
                    confidence=0.6,
                )
            else:
                claim1 = await self._argument_generator.generate_initial_claim(
                    query=query,
                    context=context,
                    agent_id="advocate-1",
                )
            debate_round.arguments.append(claim1)

            # Critic counters
            counter = await self._argument_generator.generate_counter_argument(
                original_claim=claim1,
                query=query,
                agent_id="critic-1",
            )
            debate_round.arguments.append(counter)

            # Advocate 1 rebuts
            if self._config.enable_rebuttals:
                rebuttal = await self._argument_generator.generate_rebuttal(
                    counter_argument=counter,
                    original_claim=claim1,
                    query=query,
                    agent_id="advocate-1",
                )
                if rebuttal.text:
                    debate_round.arguments.append(rebuttal)

        else:
            # Subsequent rounds: respond to previous arguments
            last_round_args = previous_arguments[-3:] if previous_arguments else []

            # Generate new perspectives
            new_claim = await self._argument_generator.generate_initial_claim(
                query=f"{query}\n\nPrevious arguments: {[a.text for a in last_round_args]}",
                context=context,
                agent_id=f"advocate-{round_num + 1}",
            )
            debate_round.arguments.append(new_claim)

            # Critic responds
            counter = await self._argument_generator.generate_counter_argument(
                original_claim=new_claim,
                query=query,
                agent_id="critic-1",
            )
            debate_round.arguments.append(counter)

        # Synthesize if enabled
        if self._config.enable_synthesis and len(debate_round.arguments) >= 2:
            synthesis = await self._argument_generator.generate_synthesis(
                arguments=debate_round.arguments,
                query=query,
                agent_id="synthesizer-1",
            )
            if synthesis.text:
                debate_round.arguments.append(synthesis)

        # Calculate round agreement
        debate_round.agreement_score = self._calculate_round_agreement(debate_round.arguments)
        debate_round.ended_at = datetime.utcnow()

        return debate_round

    def _collect_votes_from_round(
        self,
        debate_round: DebateRound,
        query: str,
    ) -> list[AgentVote]:
        """Extract implicit votes from round arguments.

        Args:
            debate_round: The round to extract votes from.
            query: Original query for context.

        Returns:
            List of AgentVote objects.
        """
        votes = []

        for arg in debate_round.arguments:
            # Each argument represents a vote for its position
            vote = AgentVote(
                agent_id=arg.author_id,
                agent_role=arg.author_role,
                position=arg.text[:100],  # Use truncated text as position identifier
                confidence=arg.confidence,
                reasoning=arg.text,
            )
            votes.append(vote)

        return votes

    def _calculate_round_agreement(self, arguments: list[Argument]) -> float:
        """Calculate agreement level within a round.

        Args:
            arguments: Arguments from the round.

        Returns:
            Agreement score between 0.0 and 1.0.
        """
        if len(arguments) < 2:
            return 1.0

        # Simple heuristic: check for synthesis arguments
        has_synthesis = any(a.argument_type == ArgumentType.SYNTHESIS for a in arguments)

        # Check for concessions
        has_concessions = any(a.argument_type == ArgumentType.CONCESSION for a in arguments)

        # Base agreement on presence of consensus indicators
        agreement = 0.5
        if has_synthesis:
            agreement += 0.3
        if has_concessions:
            agreement += 0.2

        return min(1.0, agreement)

    async def _synthesize_final_answer(
        self,
        query: str,
        arguments: list[Argument],
        consensus_result=None,
    ) -> str:
        """Synthesize final answer from debate.

        Args:
            query: Original query.
            arguments: All arguments from debate.
            consensus_result: Optional consensus metrics.

        Returns:
            Final synthesized answer.
        """
        # Prioritize synthesis arguments
        synthesis_args = [a for a in arguments if a.argument_type == ArgumentType.SYNTHESIS]
        if synthesis_args:
            # Use the last synthesis as base
            best_synthesis = synthesis_args[-1]

            system_prompt = """You are finalizing the answer from a multi-agent debate.
Provide a clear, confident final answer that:
1. Incorporates the key insights from the debate
2. Addresses the original question directly
3. Is concise but comprehensive

Do not mention the debate process itself."""

            user_prompt = f"""Original question: {query}

Best synthesis from debate:
{best_synthesis.text}

Provide the final polished answer:"""

            return await self._llm.generate(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=500,
            )

        # Fallback: use the highest confidence claim
        claims = [a for a in arguments if a.argument_type == ArgumentType.CLAIM]
        if claims:
            best_claim = max(claims, key=lambda a: a.confidence)
            return best_claim.text

        return "Unable to reach a conclusion through debate."
