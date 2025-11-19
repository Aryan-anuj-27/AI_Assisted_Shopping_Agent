# AI Assisted Shopping Agent

Building a Personalized E-Commerce Recommender Bot for Indian D2C brands.

## Research Agent System

A Perplexity-like deep research agent system using DeepSeek API for intelligent information gathering and synthesis.

### Features

- **Multi-step reasoning**: Breaks down complex queries into sub-questions
- **Web search integration**: Uses DuckDuckGo for real-time information
- **Content extraction**: Fetches and processes web page content
- **Source citation**: Provides inline citations for all claims
- **Team orchestration**: Multiple specialized agents working together
- **Follow-up suggestions**: Generates relevant follow-up questions

### Architecture

```
src/
├── api/
│   └── deepseek_client.py    # DeepSeek API client
├── agents/
│   ├── base_agent.py         # Base agent framework
│   ├── researcher_agent.py   # Main research agent
│   └── specialized_agents.py # SearchAgent, Synthesizer, etc.
├── orchestrator/
│   └── team_orchestrator.py  # Multi-agent coordination
├── search/
│   └── web_search.py         # Web search capabilities
└── config/
    └── config.py             # Configuration management
```

### Agent Team

- **ResearcherAgent**: Deep research with multi-step reasoning
- **SearchAgent**: Query optimization and search execution
- **SynthesizerAgent**: Information synthesis and analysis
- **FactCheckerAgent**: Claim verification and credibility assessment
- **SummarizerAgent**: Concise summary generation

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Aryan-anuj-27/AI_Assisted_Shopping_Agent.git
cd AI_Assisted_Shopping_Agent
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your DeepSeek API key
```

### Configuration

Edit `.env` file with your settings:

```env
# DeepSeek API Configuration
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_API_BASE=http://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat

# Search Configuration
MAX_SEARCH_RESULTS=10
SEARCH_TIMEOUT=30

# Agent Configuration
MAX_REASONING_STEPS=5
MAX_TOKENS=4096
TEMPERATURE=0.7
```

### Usage

#### Interactive Mode

```bash
python main.py
# or
python main.py --interactive
```

Commands:
- `/quick <query>` - Quick search
- `/deep <query>` - Deep research
- `/fact <claim>` - Fact check
- `/compare <items>` - Compare items
- `/quit` - Exit

#### Direct Query

```bash
python main.py "What are the trends in Indian D2C e-commerce?"
```

#### Demo Mode

```bash
python main.py --demo
```

### Programmatic Usage

```python
import asyncio
from src.agents import ResearcherAgent
from src.orchestrator import TeamOrchestrator, TaskType

async def main():
    # Single agent research
    researcher = ResearcherAgent()
    result = await researcher.execute("Your research question here")
    print(result.content)

    # Team orchestrated research
    orchestrator = TeamOrchestrator()
    result = await orchestrator.research(
        "Compare product A vs product B",
        task_type=TaskType.COMPARE
    )
    print(result.answer)

asyncio.run(main())
```

### Task Types

- `QUICK_SEARCH`: Fast information retrieval
- `DEEP_RESEARCH`: Comprehensive multi-step analysis
- `FACT_CHECK`: Verification pipeline
- `SUMMARIZE`: Content condensation
- `COMPARE`: Multi-topic comparison

### API Reference

#### DeepSeek Client

```python
from src.api import DeepSeekClient, Message

client = DeepSeekClient()

# Simple chat
response = await client.simple_chat("Hello, how are you?")

# Chat with history
messages = [
    Message(role="user", content="What is Python?")
]
response = await client.chat(messages, system_prompt="You are helpful.")
```

#### Research Agent

```python
from src.agents import ResearcherAgent

researcher = ResearcherAgent()
result = await researcher.execute(
    "Your research question",
    max_iterations=5,
    verbose=True
)

print(result.content)         # Main answer
print(result.sources)         # Source URLs
print(result.reasoning_steps) # Thinking process
```

#### Team Orchestrator

```python
from src.orchestrator import TeamOrchestrator, TaskType

orchestrator = TeamOrchestrator()

# Parallel research
results = await orchestrator.parallel_research(
    ["Query 1", "Query 2", "Query 3"],
    task_type=TaskType.QUICK_SEARCH
)
```

### Development

Run tests:
```bash
pytest tests/
```

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

### License

MIT License
