"""
Researcher Agent - A Perplexity-like deep research agent.

This agent performs multi-step research with:
- Iterative query refinement
- Web search and content extraction
- Information synthesis
- Source citation
- Step-by-step reasoning
"""

import asyncio
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console

from src.api import DeepSeekClient, Message
from src.config import get_settings
from src.search import WebSearcher, SearchResult

from .base_agent import AgentResponse, AgentState, BaseAgent


class ResearchResult(BaseModel):
    """Structured research result."""
    answer: str
    sources: list[dict] = Field(default_factory=list)
    reasoning_steps: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class ResearcherAgent(BaseAgent):
    """
    Deep research agent that mimics Perplexity's research approach.

    Features:
    - Multi-step reasoning with explicit thinking
    - Iterative search refinement
    - Content extraction and synthesis
    - Source tracking and citation
    - Follow-up question generation
    """

    def __init__(
        self,
        client: Optional[DeepSeekClient] = None,
        searcher: Optional[WebSearcher] = None,
    ):
        super().__init__(
            name="Researcher",
            description="Deep research agent with multi-step reasoning",
            client=client,
        )
        self.searcher = searcher or WebSearcher()
        self.settings = get_settings()
        self.console = Console()
        self.collected_sources: list[SearchResult] = []

    @property
    def system_prompt(self) -> str:
        return """You are an expert research assistant with deep analytical capabilities.

Your approach to research:
1. Break down complex questions into sub-questions
2. Think step-by-step about what information is needed
3. Analyze information critically and identify gaps
4. Synthesize findings into coherent answers
5. Cite sources for all factual claims
6. Acknowledge uncertainty when appropriate

When analyzing search results:
- Extract key facts and insights
- Identify contradictions or disagreements
- Note the credibility and recency of sources
- Distinguish between facts and opinions

Format your responses with:
- Clear structure and organization
- Inline citations [1], [2], etc.
- Confidence level for claims
- Suggestions for further research

Always think through your reasoning process explicitly."""

    async def execute(
        self,
        task: str,
        max_iterations: Optional[int] = None,
        verbose: bool = True,
    ) -> AgentResponse:
        """
        Execute a research task with multi-step reasoning.

        Args:
            task: The research question or topic
            max_iterations: Maximum search iterations
            verbose: Print progress to console

        Returns:
            AgentResponse with research results
        """
        max_iterations = max_iterations or self.settings.max_reasoning_steps
        self.reset()
        self.collected_sources = []
        reasoning_steps = []

        try:
            # Step 1: Understand and decompose the query
            self.set_state(AgentState.THINKING)
            if verbose:
                self.console.print(f"\n[bold blue]Step 1:[/bold blue] Analyzing query...")

            analysis = await self._analyze_query(task)
            reasoning_steps.append(f"Query Analysis: {analysis}")

            if verbose:
                self.console.print(f"[dim]{analysis[:200]}...[/dim]\n")

            # Step 2: Generate search queries
            search_queries = await self._generate_search_queries(task, analysis)
            reasoning_steps.append(f"Generated {len(search_queries)} search queries")

            if verbose:
                self.console.print("[bold blue]Step 2:[/bold blue] Generated search queries:")
                for i, q in enumerate(search_queries, 1):
                    self.console.print(f"  {i}. {q}")
                self.console.print()

            # Step 3: Perform iterative searches
            self.set_state(AgentState.SEARCHING)
            all_results = []

            for iteration in range(min(len(search_queries), max_iterations)):
                query = search_queries[iteration]

                if verbose:
                    self.console.print(
                        f"[bold blue]Step 3.{iteration + 1}:[/bold blue] "
                        f"Searching: '{query}'..."
                    )

                results = await self.searcher.search_and_fetch(
                    query,
                    max_results=5,
                    fetch_content=True,
                )

                all_results.extend(results)
                self.collected_sources.extend(results)

                if verbose:
                    self.console.print(f"  Found {len(results)} results\n")

                reasoning_steps.append(
                    f"Search '{query}': {len(results)} results"
                )

            # Step 4: Analyze and synthesize results
            self.set_state(AgentState.PROCESSING)
            if verbose:
                self.console.print("[bold blue]Step 4:[/bold blue] Analyzing results...")

            synthesis = await self._synthesize_results(task, all_results)
            reasoning_steps.append("Synthesized search results")

            # Step 5: Generate final answer
            if verbose:
                self.console.print("[bold blue]Step 5:[/bold blue] Generating answer...")

            final_answer = await self._generate_final_answer(
                task, synthesis, all_results
            )

            # Step 6: Generate follow-up questions
            follow_ups = await self._generate_follow_ups(task, final_answer)
            reasoning_steps.append(f"Generated {len(follow_ups)} follow-up questions")

            self.set_state(AgentState.COMPLETE)

            # Build source list
            sources = []
            for i, result in enumerate(all_results[:10], 1):
                sources.append({
                    "id": i,
                    "title": result.title,
                    "url": result.url,
                    "snippet": result.snippet[:200] if result.snippet else "",
                })

            return AgentResponse(
                content=final_answer,
                sources=[s["url"] for s in sources],
                metadata={
                    "sources_detail": sources,
                    "follow_up_questions": follow_ups,
                    "total_results": len(all_results),
                },
                state=AgentState.COMPLETE,
                reasoning_steps=reasoning_steps,
            )

        except Exception as e:
            self.set_state(AgentState.ERROR)
            return AgentResponse(
                content=f"Research failed: {str(e)}",
                state=AgentState.ERROR,
                reasoning_steps=reasoning_steps,
            )

    async def _analyze_query(self, query: str) -> str:
        """Analyze the research query to understand requirements."""
        prompt = f"""Analyze this research query and identify:
1. Main topic and key concepts
2. Type of information needed (facts, opinions, comparisons, etc.)
3. Potential sub-questions to explore
4. Any ambiguities that need clarification

Query: {query}

Provide a concise analysis:"""

        return await self.think(prompt)

    async def _generate_search_queries(
        self,
        original_query: str,
        analysis: str,
    ) -> list[str]:
        """Generate optimized search queries based on analysis."""
        prompt = f"""Based on this query and analysis, generate 3-5 specific search queries
that will help gather comprehensive information.

Original Query: {original_query}

Analysis: {analysis}

Generate search queries that:
- Cover different aspects of the topic
- Use specific keywords for better results
- Include both broad and specific searches

Return only the search queries, one per line:"""

        response = await self.think(prompt)

        # Parse queries from response
        queries = []
        for line in response.strip().split("\n"):
            line = line.strip()
            # Remove numbering and bullets
            if line:
                line = line.lstrip("0123456789.-) ").strip('"')
                if line and len(line) > 3:
                    queries.append(line)

        return queries[:5] if queries else [original_query]

    async def _synthesize_results(
        self,
        query: str,
        results: list[SearchResult],
    ) -> str:
        """Synthesize information from search results."""
        # Format results for analysis
        formatted_results = []
        for i, result in enumerate(results[:10], 1):
            content = result.content or result.snippet
            if content:
                formatted_results.append(
                    f"[Source {i}] {result.title}\n"
                    f"URL: {result.url}\n"
                    f"Content: {content[:1500]}\n"
                )

        results_text = "\n---\n".join(formatted_results)

        prompt = f"""Analyze these search results for the query: "{query}"

{results_text}

Provide a synthesis that:
1. Identifies key facts and findings
2. Notes any contradictions between sources
3. Highlights gaps in information
4. Assesses source credibility

Synthesis:"""

        return await self.think(prompt)

    async def _generate_final_answer(
        self,
        query: str,
        synthesis: str,
        results: list[SearchResult],
    ) -> str:
        """Generate the final comprehensive answer."""
        # Create source reference list
        source_refs = []
        for i, result in enumerate(results[:10], 1):
            source_refs.append(f"[{i}] {result.title} - {result.url}")

        sources_text = "\n".join(source_refs)

        prompt = f"""Based on the research synthesis, provide a comprehensive answer to: "{query}"

Synthesis: {synthesis}

Available sources:
{sources_text}

Requirements:
1. Provide a clear, well-structured answer
2. Use inline citations [1], [2], etc. for factual claims
3. Acknowledge any limitations or uncertainties
4. Keep the response informative but concise
5. End with key takeaways if appropriate

Answer:"""

        return await self.think(prompt)

    async def _generate_follow_ups(
        self,
        query: str,
        answer: str,
    ) -> list[str]:
        """Generate relevant follow-up questions."""
        prompt = f"""Based on this research query and answer, suggest 3 follow-up questions
that would help the user explore the topic further.

Query: {query}
Answer: {answer[:500]}...

Generate thought-provoking follow-up questions:"""

        response = await self.think(prompt)

        # Parse follow-up questions
        questions = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line and "?" in line:
                line = line.lstrip("0123456789.-) ").strip()
                if line:
                    questions.append(line)

        return questions[:3]

    async def quick_search(self, query: str) -> str:
        """
        Perform a quick search without deep analysis.

        Args:
            query: Search query

        Returns:
            Brief summary of findings
        """
        results = await self.searcher.search(query, max_results=5)

        if not results:
            return "No results found."

        # Format results
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(f"{i}. {r.title}\n   {r.snippet}\n   URL: {r.url}")

        return "\n\n".join(formatted)
