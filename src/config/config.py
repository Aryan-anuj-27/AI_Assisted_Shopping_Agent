"""
Configuration management for the Research Agent system.
"""

import os
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # DeepSeek API Configuration
    deepseek_api_key: str = Field(
        default="",
        description="API key for DeepSeek"
    )
    deepseek_api_base: str = Field(
        default="http://api.deepseek.com/v1",
        description="Base URL for DeepSeek API"
    )
    deepseek_model: str = Field(
        default="deepseek-chat",
        description="Model name to use"
    )

    # Search Configuration
    max_search_results: int = Field(
        default=10,
        description="Maximum number of search results to fetch"
    )
    search_timeout: int = Field(
        default=30,
        description="Timeout for search requests in seconds"
    )

    # Agent Configuration
    max_reasoning_steps: int = Field(
        default=5,
        description="Maximum reasoning steps for deep research"
    )
    max_tokens: int = Field(
        default=4096,
        description="Maximum tokens for LLM response"
    )
    temperature: float = Field(
        default=0.7,
        description="Temperature for LLM generation"
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
