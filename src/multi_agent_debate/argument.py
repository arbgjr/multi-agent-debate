"""Argument generation for Multi-Agent Debate.

Provides argument generation capabilities for different debate roles
using LLM-based generation with role-specific prompts.
"""

import logging
from uuid import UUID

from .config import DebateConfig
from .models import Argument, ArgumentType, DebateRole
from .protocols import LLMProviderProtocol

logger = logging.getLogger(__name__)


class ArgumentGenerator:
    """Generates arguments for debate agents.

    Uses LLM to generate role-appropriate arguments including
    claims, counter-arguments, rebuttals, and synthesis.
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: DebateConfig | None = None,
    ):
        """Initialize the argument generator.

        Args:
            llm_provider: LLM provider for text generation.
            config: Optional debate configuration.
        """
        self._llm = llm_provider
        self._config = config or DebateConfig()

    async def generate_initial_claim(
        self,
        query: str,
        context: str | None = None,
        agent_id: str = "advocate-1",
    ) -> Argument:
        """Generate an initial claim for a query.

        Args:
            query: The query to respond to.
            context: Optional context information.
            agent_id: Identifier for the generating agent.

        Returns:
            An Argument containing the initial claim.
        """
        system_prompt = """You are an advocate in a formal debate. Your role is to:
1. Present a clear, well-reasoned position on the question
2. Support your claim with logical reasoning
3. Be confident but open to refinement

Respond with a concise, focused argument (max 3-4 sentences).
Do not hedge or express uncertainty in your initial claim."""

        user_prompt = f"Question: {query}"
        if context:
            user_prompt += f"\n\nContext: {context}"
        user_prompt += "\n\nPresent your initial position on this question:"

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self._config.temperature_advocate,
            max_tokens=self._config.max_argument_length,
        )

        return Argument(
            text=response.strip(),
            argument_type=ArgumentType.CLAIM,
            author_role=DebateRole.ADVOCATE,
            author_id=agent_id,
            confidence=0.7,  # Initial confidence
        )

    async def generate_counter_argument(
        self,
        original_claim: Argument,
        query: str,
        agent_id: str = "critic-1",
    ) -> Argument:
        """Generate a counter-argument to a claim.

        Args:
            original_claim: The claim to counter.
            query: The original query for context.
            agent_id: Identifier for the generating agent.

        Returns:
            An Argument containing the counter-argument.
        """
        system_prompt = """You are a critic in a formal debate. Your role is to:
1. Identify weaknesses or gaps in the argument
2. Present alternative perspectives or evidence
3. Challenge assumptions respectfully but firmly

Focus on the strongest possible counter-argument.
Be specific and constructive, not dismissive."""

        user_prompt = f"""Original question: {query}

Claim being made: {original_claim.text}

Generate a thoughtful counter-argument that challenges this position:"""

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self._config.temperature_critic,
            max_tokens=self._config.max_argument_length,
        )

        return Argument(
            text=response.strip(),
            argument_type=ArgumentType.COUNTER,
            author_role=DebateRole.CRITIC,
            author_id=agent_id,
            parent_id=original_claim.argument_id,
            confidence=0.6,
        )

    async def generate_rebuttal(
        self,
        counter_argument: Argument,
        original_claim: Argument,
        query: str,
        agent_id: str = "advocate-1",
    ) -> Argument:
        """Generate a rebuttal to a counter-argument.

        Args:
            counter_argument: The counter-argument to rebut.
            original_claim: The original claim being defended.
            query: The original query for context.
            agent_id: Identifier for the generating agent.

        Returns:
            An Argument containing the rebuttal.
        """
        if not self._config.enable_rebuttals:
            return Argument(
                text="",
                argument_type=ArgumentType.REBUTTAL,
                author_role=DebateRole.ADVOCATE,
                author_id=agent_id,
                parent_id=counter_argument.argument_id,
            )

        system_prompt = """You are defending your position in a debate. Your role is to:
1. Address the specific criticisms raised
2. Strengthen your original argument with additional reasoning
3. Acknowledge valid points while maintaining your core position

Be respectful but firm. Concede minor points if necessary."""

        user_prompt = f"""Original question: {query}

Your original claim: {original_claim.text}

Counter-argument against you: {counter_argument.text}

Provide your rebuttal:"""

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self._config.temperature_advocate,
            max_tokens=self._config.max_argument_length,
        )

        return Argument(
            text=response.strip(),
            argument_type=ArgumentType.REBUTTAL,
            author_role=DebateRole.ADVOCATE,
            author_id=agent_id,
            parent_id=counter_argument.argument_id,
            confidence=0.65,
        )

    async def generate_synthesis(
        self,
        arguments: list[Argument],
        query: str,
        agent_id: str = "synthesizer-1",
    ) -> Argument:
        """Generate a synthesis combining multiple arguments.

        Args:
            arguments: Arguments to synthesize.
            query: The original query for context.
            agent_id: Identifier for the generating agent.

        Returns:
            An Argument containing the synthesis.
        """
        if not self._config.enable_synthesis or len(arguments) < 2:
            return Argument(
                text="",
                argument_type=ArgumentType.SYNTHESIS,
                author_role=DebateRole.SYNTHESIZER,
                author_id=agent_id,
            )

        system_prompt = """You are a synthesizer in a formal debate. Your role is to:
1. Identify common ground between different positions
2. Reconcile conflicting viewpoints where possible
3. Produce a balanced, nuanced conclusion

Focus on creating a unified answer that captures the best of each perspective."""

        arguments_text = "\n\n".join(
            f"Argument {i + 1} ({arg.argument_type.value} by {arg.author_role.value}):\n{arg.text}"
            for i, arg in enumerate(arguments)
        )

        user_prompt = f"""Original question: {query}

Arguments presented:
{arguments_text}

Synthesize these viewpoints into a coherent, balanced response:"""

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self._config.temperature_synthesizer,
            max_tokens=self._config.max_argument_length,
        )

        return Argument(
            text=response.strip(),
            argument_type=ArgumentType.SYNTHESIS,
            author_role=DebateRole.SYNTHESIZER,
            author_id=agent_id,
            confidence=0.75,
        )

    async def evaluate_argument_strength(
        self,
        argument: Argument,
        query: str,
    ) -> float:
        """Evaluate the strength of an argument.

        Args:
            argument: The argument to evaluate.
            query: The original query for context.

        Returns:
            Strength score between 0.0 and 1.0.
        """
        system_prompt = """You are an impartial judge evaluating argument quality.
Rate the argument on a scale of 0-100 based on:
- Logical coherence
- Relevance to the question
- Strength of reasoning
- Clarity of expression

Respond with ONLY a number between 0 and 100."""

        user_prompt = f"""Question: {query}

Argument to evaluate:
{argument.text}

Score (0-100):"""

        response = await self._llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,  # Very deterministic for scoring
            max_tokens=10,
        )

        try:
            # Extract numeric score
            score_text = "".join(c for c in response if c.isdigit())
            if score_text:
                score = int(score_text)
                return min(100, max(0, score)) / 100.0
        except ValueError:
            logger.warning(f"Failed to parse argument score: {response}")

        return 0.5  # Default to neutral if parsing fails
