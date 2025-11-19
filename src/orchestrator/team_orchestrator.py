"""
Team Orchestrator - Coordinates multiple agents for complex research tasks.

This module provides a framework for orchestrating teams of specialized
agents to work together on research tasks.
"""

import asyncio
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.api import DeepSeekClient
from src.agents import (
    BaseAgent,
    ResearcherAgent,
    SearchAgent,
    SynthesizerAgent,
    FactCheckerAgent,
    SummarizerAgent,
    AgentResponse,
    AgentState,
)


class TaskType(str, Enum):
    """Types of research tasks."""
    QUICK_SEARCH = "quick_search"
    DEEP_RESEARCH = "deep_research"
    FACT_CHECK = "fact_check"
    SUMMARIZE = "summarize"
    COMPARE = "compare"


class TeamResult(BaseModel):
    """Result from team research."""
    task: str
    task_type: TaskType
    answer: str
    sources: list[str] = Field(default_factory=list)
    agent_contributions: dict[str, str] = Field(default_factory=dict)
    reasoning_steps: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    execution_time: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)


class ResearchTeam:
    """
    A team of specialized agents that work together on research tasks.

    The team consists of:
    - SearchAgent: Query optimization and search execution
    - SynthesizerAgent: Information synthesis
    - FactCheckerAgent: Claim verification
    - SummarizerAgent: Summary generation
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        self.client = client or DeepSeekClient()
        self.search_agent = SearchAgent(client=self.client)
        self.synthesizer = SynthesizerAgent(client=self.client)
        self.fact_checker = FactCheckerAgent(client=self.client)
        self.summarizer = SummarizerAgent(client=self.client)

    def get_agents(self) -> dict[str, BaseAgent]:
        """Get all agents in the team."""
        return {
            "search": self.search_agent,
            "synthesizer": self.synthesizer,
            "fact_checker": self.fact_checker,
            "summarizer": self.summarizer,
        }


class TeamOrchestrator:
    """
    Orchestrates multiple agents to complete complex research tasks.

    Supports different research workflows:
    - Quick search: Fast information retrieval
    - Deep research: Comprehensive multi-step analysis
    - Fact checking: Verification pipeline
    - Summarization: Content condensation
    - Comparison: Multi-topic analysis
    """

    def __init__(self, client: Optional[DeepSeekClient] = None):
        self.client = client or DeepSeekClient()
        self.team = ResearchTeam(client=self.client)
        self.researcher = ResearcherAgent(client=self.client)
        self.console = Console()

    async def research(
        self,
        task: str,
        task_type: TaskType = TaskType.DEEP_RESEARCH,
        verbose: bool = True,
    ) -> TeamResult:
        """
        Execute a research task with the appropriate workflow.

        Args:
            task: Research task or question
            task_type: Type of research to perform
            verbose: Print progress to console

        Returns:
            TeamResult with comprehensive findings
        """
        start_time = datetime.now()

        if verbose:
            self.console.print(Panel(
                f"[bold]Research Task:[/bold] {task}\n"
                f"[bold]Type:[/bold] {task_type.value}",
                title="Research Team",
                border_style="blue",
            ))

        # Route to appropriate workflow
        if task_type == TaskType.QUICK_SEARCH:
            result = await self._quick_search_workflow(task, verbose)
        elif task_type == TaskType.DEEP_RESEARCH:
            result = await self._deep_research_workflow(task, verbose)
        elif task_type == TaskType.FACT_CHECK:
            result = await self._fact_check_workflow(task, verbose)
        elif task_type == TaskType.SUMMARIZE:
            result = await self._summarize_workflow(task, verbose)
        elif task_type == TaskType.COMPARE:
            result = await self._compare_workflow(task, verbose)
        else:
            result = await self._deep_research_workflow(task, verbose)

        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        result.execution_time = execution_time

        if verbose:
            self.console.print(Panel(
                f"[green]Research completed in {execution_time:.1f}s[/green]",
                title="Complete",
                border_style="green",
            ))

        return result

    async def _quick_search_workflow(
        self,
        task: str,
        verbose: bool,
    ) -> TeamResult:
        """Quick search workflow using SearchAgent."""
        contributions = {}
        reasoning_steps = []

        # Generate search queries
        if verbose:
            self.console.print("\n[bold]Generating search queries...[/bold]")

        query_response = await self.team.search_agent.execute(task)
        queries = query_response.metadata.get("queries", [task])
        contributions["search_agent"] = query_response.content
        reasoning_steps.append(f"Generated {len(queries)} search queries")

        # Execute searches
        all_results = []
        for query in queries[:3]:
            if verbose:
                self.console.print(f"  Searching: {query}")
            results = await self.team.search_agent.search(query, max_results=5)
            all_results.extend(results)

        reasoning_steps.append(f"Found {len(all_results)} total results")

        # Quick synthesis
        if all_results:
            synth_response = await self.team.synthesizer.execute(
                task, sources=all_results[:10]
            )
            answer = synth_response.content
            contributions["synthesizer"] = answer
        else:
            answer = "No results found for this query."

        return TeamResult(
            task=task,
            task_type=TaskType.QUICK_SEARCH,
            answer=answer,
            sources=[r.url for r in all_results[:10]],
            agent_contributions=contributions,
            reasoning_steps=reasoning_steps,
        )

    async def _deep_research_workflow(
        self,
        task: str,
        verbose: bool,
    ) -> TeamResult:
        """Deep research workflow using ResearcherAgent with team support."""
        contributions = {}
        reasoning_steps = []

        # Use main researcher for deep analysis
        research_response = await self.researcher.execute(
            task, verbose=verbose
        )

        contributions["researcher"] = research_response.content
        reasoning_steps.extend(research_response.reasoning_steps)

        # Fact-check key claims (in parallel)
        if verbose:
            self.console.print("\n[bold]Verifying key claims...[/bold]")

        fact_check_response = await self.team.fact_checker.execute(
            task, claims=[research_response.content[:1000]]
        )
        contributions["fact_checker"] = fact_check_response.content
        reasoning_steps.append("Verified key claims")

        # Generate final summary
        summary_response = await self.team.summarizer.execute(
            task,
            content=research_response.content,
            length="medium",
        )
        contributions["summarizer"] = summary_response.content

        return TeamResult(
            task=task,
            task_type=TaskType.DEEP_RESEARCH,
            answer=research_response.content,
            sources=research_response.sources,
            agent_contributions=contributions,
            reasoning_steps=reasoning_steps,
            follow_up_questions=research_response.metadata.get(
                "follow_up_questions", []
            ),
        )

    async def _fact_check_workflow(
        self,
        task: str,
        verbose: bool,
    ) -> TeamResult:
        """Fact-checking workflow."""
        contributions = {}
        reasoning_steps = []

        if verbose:
            self.console.print("\n[bold]Starting fact-check...[/bold]")

        # Verify with search
        response = await self.team.fact_checker.verify_with_search(task)

        contributions["fact_checker"] = response.content
        reasoning_steps.append("Searched for verification evidence")
        reasoning_steps.append("Analyzed source credibility")
        reasoning_steps.append("Generated verification report")

        return TeamResult(
            task=task,
            task_type=TaskType.FACT_CHECK,
            answer=response.content,
            sources=response.sources,
            agent_contributions=contributions,
            reasoning_steps=reasoning_steps,
        )

    async def _summarize_workflow(
        self,
        task: str,
        verbose: bool,
    ) -> TeamResult:
        """Summarization workflow."""
        contributions = {}
        reasoning_steps = []

        if verbose:
            self.console.print("\n[bold]Generating summary...[/bold]")

        # First search for content
        search_response = await self.team.search_agent.execute(task)
        queries = search_response.metadata.get("queries", [task])

        results = await self.team.search_agent.search(queries[0], max_results=5)
        reasoning_steps.append(f"Gathered {len(results)} sources")

        # Synthesize content
        if results:
            synth_response = await self.team.synthesizer.execute(
                task, sources=results
            )
            contributions["synthesizer"] = synth_response.content

            # Create summary
            summary_response = await self.team.summarizer.execute(
                task,
                content=synth_response.content,
                length="medium",
            )
            contributions["summarizer"] = summary_response.content
            answer = summary_response.content

            # Also get bullet points
            bullets = await self.team.summarizer.bullet_points(
                synth_response.content
            )
            contributions["bullet_points"] = bullets.content
        else:
            answer = "Unable to find content to summarize."

        reasoning_steps.append("Synthesized information")
        reasoning_steps.append("Generated summary")

        return TeamResult(
            task=task,
            task_type=TaskType.SUMMARIZE,
            answer=answer,
            sources=[r.url for r in results] if results else [],
            agent_contributions=contributions,
            reasoning_steps=reasoning_steps,
        )

    async def _compare_workflow(
        self,
        task: str,
        verbose: bool,
    ) -> TeamResult:
        """Comparison workflow for multiple topics."""
        contributions = {}
        reasoning_steps = []

        if verbose:
            self.console.print("\n[bold]Starting comparison analysis...[/bold]")

        # Generate comparison queries
        prompt = f"""For this comparison task: "{task}"

Generate specific search queries for each item being compared.
Return one query per line:"""

        search_response = await self.team.search_agent.think(prompt)
        queries = [
            q.strip().lstrip("0123456789.-) ")
            for q in search_response.split("\n")
            if q.strip()
        ][:4]

        contributions["search_agent"] = "\n".join(queries)
        reasoning_steps.append(f"Generated {len(queries)} comparison queries")

        # Search for each topic in parallel
        search_tasks = [
            self.team.search_agent.search(q, max_results=5)
            for q in queries
        ]
        all_results = await asyncio.gather(*search_tasks)

        # Flatten results
        flat_results = []
        for results in all_results:
            flat_results.extend(results)

        reasoning_steps.append(f"Gathered {len(flat_results)} total results")

        # Synthesize comparison
        synth_prompt = f"""Create a detailed comparison for: "{task}"

Analyze the similarities and differences between the items.
Structure your comparison with clear categories."""

        synth_response = await self.team.synthesizer.execute(
            synth_prompt, sources=flat_results[:15]
        )
        contributions["synthesizer"] = synth_response.content

        return TeamResult(
            task=task,
            task_type=TaskType.COMPARE,
            answer=synth_response.content,
            sources=[r.url for r in flat_results[:10]],
            agent_contributions=contributions,
            reasoning_steps=reasoning_steps,
        )

    async def parallel_research(
        self,
        tasks: list[str],
        task_type: TaskType = TaskType.QUICK_SEARCH,
    ) -> list[TeamResult]:
        """
        Execute multiple research tasks in parallel.

        Args:
            tasks: List of research tasks
            task_type: Type of research for all tasks

        Returns:
            List of TeamResults
        """
        research_tasks = [
            self.research(task, task_type, verbose=False)
            for task in tasks
        ]

        results = await asyncio.gather(*research_tasks)
        return list(results)
