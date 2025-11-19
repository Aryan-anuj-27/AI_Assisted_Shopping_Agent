"""
Specialized agents for the research team.

Each agent has a specific role in the research pipeline:
- SearchAgent: Optimized search query generation and execution
- SynthesizerAgent: Information synthesis and analysis
- FactCheckerAgent: Verification and credibility assessment
- SummarizerAgent: Concise summary generation
"""

from typing import Optional

from src.api import DeepSeekClient
from src.search import WebSearcher, SearchResult

from .base_agent import AgentResponse, AgentState, BaseAgent


class SearchAgent(BaseAgent):
    """
    Agent specialized in search query generation and optimization.

    Focuses on:
    - Breaking down complex queries
    - Generating targeted search terms
    - Optimizing queries for better results
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="SearchAgent",
            description="Specialized in search query optimization",
            client=client,
        )
        self.searcher = WebSearcher()

    @property
    def system_prompt(self) -> str:
        return """You are a search optimization expert. Your role is to:
1. Analyze research questions
2. Generate optimal search queries
3. Identify the best keywords and phrases
4. Consider different angles to approach a topic

Always think about:
- What specific terms will yield the best results?
- How can the query be broken into sub-searches?
- What synonyms or related terms should be included?

Be concise and focused on generating effective search queries."""

    async def execute(self, task: str, **kwargs) -> AgentResponse:
        """Generate optimized search queries for a research task."""
        self.set_state(AgentState.THINKING)

        prompt = f"""Generate optimal search queries for this research task:

Task: {task}

Create 5 search queries that:
1. Cover different aspects of the topic
2. Use specific, targeted keywords
3. Progress from general to specific
4. Include variations and synonyms

Return one query per line:"""

        response = await self.think(prompt)

        # Parse queries
        queries = []
        for line in response.strip().split("\n"):
            line = line.strip().lstrip("0123456789.-) ").strip('"')
            if line and len(line) > 3:
                queries.append(line)

        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content="\n".join(queries),
            metadata={"queries": queries[:5]},
            state=AgentState.COMPLETE,
        )

    async def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Execute a search and return results."""
        self.set_state(AgentState.SEARCHING)
        results = await self.searcher.search_and_fetch(query, max_results)
        self.set_state(AgentState.COMPLETE)
        return results


class SynthesizerAgent(BaseAgent):
    """
    Agent specialized in synthesizing information from multiple sources.

    Focuses on:
    - Combining information coherently
    - Identifying patterns and themes
    - Resolving contradictions
    - Creating comprehensive overviews
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="SynthesizerAgent",
            description="Specialized in information synthesis",
            client=client,
        )

    @property
    def system_prompt(self) -> str:
        return """You are an expert information synthesizer. Your role is to:
1. Combine information from multiple sources
2. Identify common themes and patterns
3. Resolve contradictions between sources
4. Create coherent, comprehensive summaries

When synthesizing:
- Maintain objectivity
- Weight sources by credibility
- Highlight consensus and disagreements
- Preserve important nuances

Structure your synthesis clearly with logical flow."""

    async def execute(self, task: str, **kwargs) -> AgentResponse:
        """Synthesize information from provided sources."""
        sources = kwargs.get("sources", [])
        self.set_state(AgentState.PROCESSING)

        # Format sources
        source_text = ""
        for i, source in enumerate(sources, 1):
            if isinstance(source, SearchResult):
                content = source.content or source.snippet
                source_text += f"\n[Source {i}] {source.title}\n{content}\n"
            elif isinstance(source, dict):
                source_text += f"\n[Source {i}] {source.get('title', 'Unknown')}\n{source.get('content', source.get('snippet', ''))}\n"
            else:
                source_text += f"\n[Source {i}]\n{str(source)}\n"

        prompt = f"""Synthesize information from these sources for the task: "{task}"

Sources:
{source_text}

Provide a synthesis that:
1. Combines key information coherently
2. Identifies main themes and findings
3. Notes any contradictions
4. Highlights consensus points

Synthesis:"""

        response = await self.think(prompt)
        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content=response,
            metadata={"num_sources": len(sources)},
            state=AgentState.COMPLETE,
        )


class FactCheckerAgent(BaseAgent):
    """
    Agent specialized in fact-checking and credibility assessment.

    Focuses on:
    - Verifying claims against sources
    - Assessing source credibility
    - Identifying potential misinformation
    - Rating confidence levels
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="FactCheckerAgent",
            description="Specialized in fact verification",
            client=client,
        )
        self.searcher = WebSearcher()

    @property
    def system_prompt(self) -> str:
        return """You are an expert fact-checker. Your role is to:
1. Verify claims against reliable sources
2. Assess source credibility and bias
3. Identify unsupported or misleading claims
4. Provide confidence ratings for facts

When fact-checking:
- Look for primary sources
- Consider source reputation
- Check for consensus among experts
- Note any conflicting information

Always provide clear reasoning for your assessments."""

    async def execute(self, task: str, **kwargs) -> AgentResponse:
        """Fact-check claims and assess credibility."""
        claims = kwargs.get("claims", [task])
        self.set_state(AgentState.PROCESSING)

        # Format claims for checking
        if isinstance(claims, str):
            claims = [claims]

        claims_text = "\n".join(f"- {claim}" for claim in claims)

        prompt = f"""Fact-check these claims:

{claims_text}

For each claim, provide:
1. Verification status (Verified/Partially True/Unverified/False)
2. Supporting evidence
3. Confidence level (High/Medium/Low)
4. Reasoning for your assessment

Be thorough and objective in your analysis:"""

        response = await self.think(prompt)
        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content=response,
            metadata={"num_claims": len(claims)},
            state=AgentState.COMPLETE,
        )

    async def verify_with_search(self, claim: str) -> AgentResponse:
        """Verify a claim by searching for supporting evidence."""
        self.set_state(AgentState.SEARCHING)

        # Search for verification
        results = await self.searcher.search_and_fetch(
            f"fact check: {claim}",
            max_results=5,
        )

        self.set_state(AgentState.PROCESSING)

        # Analyze results
        source_text = ""
        for i, r in enumerate(results, 1):
            content = r.content or r.snippet
            source_text += f"[{i}] {r.title}: {content[:500]}\n"

        prompt = f"""Based on these search results, verify this claim:

Claim: {claim}

Search Results:
{source_text}

Provide verification with confidence level and supporting evidence:"""

        response = await self.think(prompt)
        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content=response,
            sources=[r.url for r in results],
            state=AgentState.COMPLETE,
        )


class SummarizerAgent(BaseAgent):
    """
    Agent specialized in creating concise summaries.

    Focuses on:
    - Extracting key points
    - Creating different summary lengths
    - Maintaining accuracy while condensing
    - Highlighting critical information
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="SummarizerAgent",
            description="Specialized in summarization",
            client=client,
        )

    @property
    def system_prompt(self) -> str:
        return """You are an expert summarizer. Your role is to:
1. Extract key points from text
2. Create concise, accurate summaries
3. Maintain important nuances
4. Adapt length to requirements

When summarizing:
- Identify the main message
- Preserve critical details
- Remove redundancy
- Use clear, direct language

Create summaries that capture the essence while being brief."""

    async def execute(self, task: str, **kwargs) -> AgentResponse:
        """Create a summary of the provided content."""
        content = kwargs.get("content", task)
        length = kwargs.get("length", "medium")  # short, medium, long
        self.set_state(AgentState.PROCESSING)

        length_instructions = {
            "short": "Create a 2-3 sentence summary",
            "medium": "Create a paragraph summary (5-7 sentences)",
            "long": "Create a comprehensive summary with key points",
        }

        prompt = f"""Summarize the following content:

{content}

Instructions: {length_instructions.get(length, length_instructions['medium'])}

Summary:"""

        response = await self.think(prompt)
        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content=response,
            metadata={"summary_length": length},
            state=AgentState.COMPLETE,
        )

    async def bullet_points(self, content: str, max_points: int = 5) -> AgentResponse:
        """Extract key points as bullet points."""
        self.set_state(AgentState.PROCESSING)

        prompt = f"""Extract the {max_points} most important points from this content:

{content}

Return as bullet points:"""

        response = await self.think(prompt)
        self.set_state(AgentState.COMPLETE)

        return AgentResponse(
            content=response,
            metadata={"max_points": max_points},
            state=AgentState.COMPLETE,
        )
