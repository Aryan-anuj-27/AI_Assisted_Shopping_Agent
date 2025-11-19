"""
AI Assisted Shopping Agent - Research Agent System

Main entry point demonstrating the research agent capabilities.
"""

import asyncio
import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from src.agents import ResearcherAgent
from src.orchestrator import TeamOrchestrator, TaskType


console = Console()


async def demo_single_agent():
    """Demonstrate single researcher agent."""
    console.print("\n" + "=" * 60)
    console.print("[bold blue]Demo 1: Single Researcher Agent[/bold blue]")
    console.print("=" * 60)

    researcher = ResearcherAgent()

    query = "What are the latest trends in Indian D2C e-commerce brands?"

    console.print(f"\n[bold]Query:[/bold] {query}\n")

    result = await researcher.execute(query, verbose=True)

    console.print("\n[bold green]Research Results:[/bold green]")
    console.print(Panel(
        Markdown(result.content),
        title="Answer",
        border_style="green",
    ))

    if result.sources:
        console.print("\n[bold]Sources:[/bold]")
        for i, source in enumerate(result.sources[:5], 1):
            console.print(f"  [{i}] {source}")

    if result.metadata.get("follow_up_questions"):
        console.print("\n[bold]Follow-up Questions:[/bold]")
        for q in result.metadata["follow_up_questions"]:
            console.print(f"  - {q}")


async def demo_team_orchestrator():
    """Demonstrate team orchestrator with multiple agents."""
    console.print("\n" + "=" * 60)
    console.print("[bold blue]Demo 2: Team Orchestrator[/bold blue]")
    console.print("=" * 60)

    orchestrator = TeamOrchestrator()

    # Deep research example
    query = "Compare the business models of Mamaearth and The Whole Truth"

    result = await orchestrator.research(
        query,
        task_type=TaskType.DEEP_RESEARCH,
        verbose=True,
    )

    console.print("\n[bold green]Team Research Results:[/bold green]")
    console.print(Panel(
        Markdown(result.answer),
        title="Final Answer",
        border_style="green",
    ))

    console.print(f"\n[dim]Execution time: {result.execution_time:.1f}s[/dim]")
    console.print(f"[dim]Sources: {len(result.sources)}[/dim]")


async def demo_quick_search():
    """Demonstrate quick search functionality."""
    console.print("\n" + "=" * 60)
    console.print("[bold blue]Demo 3: Quick Search[/bold blue]")
    console.print("=" * 60)

    orchestrator = TeamOrchestrator()

    query = "Best practices for product recommendations in e-commerce"

    result = await orchestrator.research(
        query,
        task_type=TaskType.QUICK_SEARCH,
        verbose=True,
    )

    console.print("\n[bold green]Quick Search Results:[/bold green]")
    console.print(result.answer)


async def demo_fact_check():
    """Demonstrate fact-checking functionality."""
    console.print("\n" + "=" * 60)
    console.print("[bold blue]Demo 4: Fact Checking[/bold blue]")
    console.print("=" * 60)

    orchestrator = TeamOrchestrator()

    claim = "India's D2C market is expected to reach $100 billion by 2025"

    result = await orchestrator.research(
        claim,
        task_type=TaskType.FACT_CHECK,
        verbose=True,
    )

    console.print("\n[bold green]Fact Check Results:[/bold green]")
    console.print(result.answer)


async def interactive_mode():
    """Run in interactive mode."""
    console.print("\n" + "=" * 60)
    console.print("[bold blue]Interactive Research Mode[/bold blue]")
    console.print("=" * 60)

    orchestrator = TeamOrchestrator()

    console.print("\nCommands:")
    console.print("  [bold]/quick[/bold] <query>  - Quick search")
    console.print("  [bold]/deep[/bold] <query>   - Deep research")
    console.print("  [bold]/fact[/bold] <claim>   - Fact check")
    console.print("  [bold]/compare[/bold] <items> - Compare items")
    console.print("  [bold]/quit[/bold]           - Exit")
    console.print()

    while True:
        try:
            user_input = console.input("[bold blue]Research>[/bold blue] ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["/quit", "/exit", "quit", "exit"]:
                console.print("[dim]Goodbye![/dim]")
                break

            # Parse command
            task_type = TaskType.DEEP_RESEARCH
            query = user_input

            if user_input.startswith("/quick "):
                task_type = TaskType.QUICK_SEARCH
                query = user_input[7:]
            elif user_input.startswith("/deep "):
                task_type = TaskType.DEEP_RESEARCH
                query = user_input[6:]
            elif user_input.startswith("/fact "):
                task_type = TaskType.FACT_CHECK
                query = user_input[6:]
            elif user_input.startswith("/compare "):
                task_type = TaskType.COMPARE
                query = user_input[9:]

            if not query:
                console.print("[red]Please provide a query[/red]")
                continue

            result = await orchestrator.research(
                query,
                task_type=task_type,
                verbose=True,
            )

            console.print("\n[bold green]Results:[/bold green]")
            console.print(Panel(
                Markdown(result.answer),
                border_style="green",
            ))

            if result.sources:
                console.print("\n[bold]Sources:[/bold]")
                for i, source in enumerate(result.sources[:5], 1):
                    console.print(f"  [{i}] {source}")

            console.print()

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type /quit to exit.[/dim]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


async def main():
    """Main entry point."""
    console.print(Panel(
        "[bold]AI Research Agent System[/bold]\n\n"
        "A Perplexity-like research agent using DeepSeek API",
        title="Welcome",
        border_style="blue",
    ))

    if len(sys.argv) > 1:
        if sys.argv[1] == "--interactive" or sys.argv[1] == "-i":
            await interactive_mode()
        elif sys.argv[1] == "--demo":
            await demo_single_agent()
            await demo_quick_search()
        else:
            # Treat as a query
            query = " ".join(sys.argv[1:])
            orchestrator = TeamOrchestrator()
            result = await orchestrator.research(query, verbose=True)
            console.print("\n" + result.answer)
    else:
        # Default: run interactive mode
        await interactive_mode()


if __name__ == "__main__":
    asyncio.run(main())
