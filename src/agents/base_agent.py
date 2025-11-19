"""
Base agent framework for the research system.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.api import DeepSeekClient, Message


class AgentState(str, Enum):
    """Agent execution states."""
    IDLE = "idle"
    THINKING = "thinking"
    SEARCHING = "searching"
    PROCESSING = "processing"
    COMPLETE = "complete"
    ERROR = "error"


class AgentResponse(BaseModel):
    """Standard response from an agent."""
    content: str
    sources: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    state: AgentState = AgentState.COMPLETE
    reasoning_steps: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.

    Provides common functionality for LLM interaction,
    state management, and response formatting.
    """

    def __init__(
        self,
        name: str,
        description: str,
        client: Optional[DeepSeekClient] = None,
    ):
        self.name = name
        self.description = description
        self.client = client or DeepSeekClient()
        self.state = AgentState.IDLE
        self.conversation_history: list[Message] = []

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Return the system prompt for this agent."""
        pass

    @abstractmethod
    async def execute(self, task: str, **kwargs) -> AgentResponse:
        """
        Execute the agent's main task.

        Args:
            task: The task description or query
            **kwargs: Additional parameters

        Returns:
            AgentResponse with the result
        """
        pass

    async def think(self, prompt: str) -> str:
        """
        Send a thinking prompt to the LLM.

        Args:
            prompt: The prompt to think about

        Returns:
            The LLM's response
        """
        self.state = AgentState.THINKING

        message = Message(role="user", content=prompt)
        self.conversation_history.append(message)

        response = await self.client.chat(
            self.conversation_history,
            system_prompt=self.system_prompt,
        )

        assistant_message = Message(role="assistant", content=response.content)
        self.conversation_history.append(assistant_message)

        return response.content

    async def chat(self, message: str) -> str:
        """
        Send a chat message and get a response.

        Args:
            message: User message

        Returns:
            Assistant's response
        """
        return await self.think(message)

    def reset(self):
        """Reset the agent's state and conversation history."""
        self.state = AgentState.IDLE
        self.conversation_history = []

    def get_state(self) -> AgentState:
        """Get current agent state."""
        return self.state

    def set_state(self, state: AgentState):
        """Set agent state."""
        self.state = state
