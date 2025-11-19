"""
Web search capabilities for the research agent.

Uses DuckDuckGo search and web scraping for gathering information.
"""

import asyncio
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from pydantic import BaseModel
from trafilatura import extract

from src.config import get_settings


class SearchResult(BaseModel):
    """A single search result."""
    title: str
    url: str
    snippet: str
    content: Optional[str] = None  # Full page content if fetched


class WebSearcher:
    """
    Web search and content extraction utility.

    Combines DuckDuckGo search with content extraction for
    comprehensive research capabilities.
    """

    def __init__(self):
        settings = get_settings()
        self.max_results = settings.max_search_results
        self.timeout = settings.search_timeout

    async def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        region: str = "wt-wt",
    ) -> list[SearchResult]:
        """
        Perform a web search using DuckDuckGo.

        Args:
            query: Search query
            max_results: Maximum number of results (defaults to config)
            region: Search region (default: worldwide)

        Returns:
            List of search results
        """
        max_results = max_results or self.max_results

        # Run in thread pool since DDGS is synchronous
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self._search_sync,
            query,
            max_results,
            region,
        )

        return results

    def _search_sync(
        self,
        query: str,
        max_results: int,
        region: str,
    ) -> list[SearchResult]:
        """Synchronous search implementation."""
        results = []

        try:
            with DDGS() as ddgs:
                search_results = ddgs.text(
                    query,
                    region=region,
                    max_results=max_results,
                )

                for r in search_results:
                    results.append(SearchResult(
                        title=r.get("title", ""),
                        url=r.get("href", r.get("link", "")),
                        snippet=r.get("body", r.get("snippet", "")),
                    ))
        except Exception as e:
            print(f"Search error: {e}")

        return results

    async def fetch_page_content(
        self,
        url: str,
        timeout: Optional[int] = None,
    ) -> Optional[str]:
        """
        Fetch and extract main content from a webpage.

        Args:
            url: URL to fetch
            timeout: Request timeout in seconds

        Returns:
            Extracted text content or None if failed
        """
        timeout = timeout or self.timeout

        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
            ) as client:
                response = await client.get(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"
                    },
                )
                response.raise_for_status()
                html = response.text

            # Extract main content using trafilatura
            content = extract(
                html,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
            )

            if content:
                return content

            # Fallback to BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")

            # Remove script and style elements
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.decompose()

            # Get text content
            text = soup.get_text(separator="\n", strip=True)

            # Clean up whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            return "\n".join(lines)

        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return None

    async def search_and_fetch(
        self,
        query: str,
        max_results: Optional[int] = None,
        fetch_content: bool = True,
        max_content_length: int = 5000,
    ) -> list[SearchResult]:
        """
        Search and optionally fetch full content for each result.

        Args:
            query: Search query
            max_results: Maximum number of results
            fetch_content: Whether to fetch full page content
            max_content_length: Maximum content length per result

        Returns:
            List of search results with optional content
        """
        results = await self.search(query, max_results)

        if not fetch_content:
            return results

        # Fetch content for each result concurrently
        async def fetch_result_content(result: SearchResult) -> SearchResult:
            content = await self.fetch_page_content(result.url)
            if content:
                # Truncate if too long
                if len(content) > max_content_length:
                    content = content[:max_content_length] + "..."
                result.content = content
            return result

        tasks = [fetch_result_content(r) for r in results]
        results = await asyncio.gather(*tasks)

        return results

    async def news_search(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> list[SearchResult]:
        """
        Search for news articles.

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of news search results
        """
        max_results = max_results or self.max_results

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self._news_search_sync,
            query,
            max_results,
        )

        return results

    def _news_search_sync(
        self,
        query: str,
        max_results: int,
    ) -> list[SearchResult]:
        """Synchronous news search implementation."""
        results = []

        try:
            with DDGS() as ddgs:
                news_results = ddgs.news(
                    query,
                    max_results=max_results,
                )

                for r in news_results:
                    results.append(SearchResult(
                        title=r.get("title", ""),
                        url=r.get("url", r.get("link", "")),
                        snippet=r.get("body", r.get("excerpt", "")),
                    ))
        except Exception as e:
            print(f"News search error: {e}")

        return results
