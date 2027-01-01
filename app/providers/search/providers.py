"""Search providers: SearXNG with DuckDuckGo + Google News RSS live web search fallback."""

import logging
from urllib.parse import parse_qs, quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup

from app.core.config import get_settings
from app.core.constants import SearchProviderName
from app.providers.base import ProviderHealth, SearchProvider

logger = logging.getLogger(__name__)

AUTHORITATIVE_DOMAINS = {
    "reuters.com",
    "bloomberg.com",
    "bbc.com",
    "apnews.com",
    "wikipedia.org",
    "github.com",
    "python.org",
    "openai.com",
    "finance.yahoo.com",
    "coinmarketcap.com",
    "coingecko.com",
    "gov",
    "edu",
}


def _rank_results(results: list[dict[str, str]], max_results: int) -> list[dict[str, str]]:
    """Deduplicate by URL and rank authoritative domains first."""
    seen: set[str] = set()
    cleaned: list[dict[str, str]] = []
    for item in results:
        url = (item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        cleaned.append(item)

    def _score(item: dict[str, str]) -> int:
        domain = urlparse(item.get("url", "")).netloc.lower()
        score = 2 if item.get("snippet") else 0
        if any(auth in domain for auth in AUTHORITATIVE_DOMAINS):
            score += 10
        return score

    cleaned.sort(key=_score, reverse=True)
    return cleaned[:max_results]


class DuckDuckGoSearchProvider(SearchProvider):
    """Live online web search via DuckDuckGo HTML with Google News RSS fallback."""

    name = "duckduckgo"
    is_paid = False

    def __init__(self, endpoint_url: str = "https://html.duckduckgo.com/html/") -> None:
        self.endpoint_url = endpoint_url

    async def _search_google_news(self, query: str, max_results: int) -> list[dict[str, str]]:
        rss_url = (
            f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        )
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
                resp = await client.get(rss_url)
                if resp.status_code != 200:
                    return []
                soup = BeautifulSoup(resp.text, "html.parser")
                items: list[dict[str, str]] = []
                for elem in soup.find_all("item")[:max_results]:
                    title_tag = elem.find("title")
                    link_tag = elem.find("link")
                    pub_tag = elem.find("pubdate") or elem.find("pubDate")
                    title = title_tag.get_text(strip=True) if title_tag else ""
                    link = (
                        (
                            link_tag.get_text(strip=True)
                            or (
                                str(link_tag.next_sibling).strip()
                                if link_tag and link_tag.next_sibling
                                else ""
                            )
                        )
                        if link_tag
                        else ""
                    )
                    pub = pub_tag.get_text(strip=True) if pub_tag else ""
                    if title and link:
                        items.append(
                            {
                                "title": title,
                                "url": link,
                                "snippet": f"Published {pub}" if pub else title,
                            }
                        )
                return items
        except Exception as exc:
            logger.debug("Google News RSS fallback failed: %s", exc)
            return []

    async def search(self, query: str, *, max_results: int = 5) -> list[dict[str, str]]:
        clean_query = query.strip()
        if not clean_query:
            return []

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
        results: list[dict[str, str]] = []
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
                resp = await client.post(
                    self.endpoint_url,
                    data={"q": clean_query, "b": ""},
                    headers=headers,
                )
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for card in soup.find_all("div", class_="result"):
                        title_tag = card.find("a", class_="result__a")
                        snippet_tag = card.find("a", class_="result__snippet")
                        if not title_tag:
                            continue
                        raw_href = str(title_tag.get("href", ""))
                        clean_url = raw_href
                        if "uddg=" in raw_href:
                            qs = parse_qs(urlparse(raw_href).query)
                            if "uddg" in qs:
                                clean_url = qs["uddg"][0]
                        elif raw_href.startswith("//"):
                            clean_url = f"https:{raw_href}"
                        if clean_url.startswith(("http://", "https://")):
                            results.append(
                                {
                                    "title": title_tag.get_text(strip=True),
                                    "url": clean_url,
                                    "snippet": (
                                        snippet_tag.get_text(strip=True) if snippet_tag else ""
                                    ),
                                }
                            )
        except Exception as exc:
            logger.debug("DuckDuckGo search failed: %s", exc)

        if not results:
            results = await self._search_google_news(clean_query, max_results)
        return _rank_results(results, max_results)

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name=self.name,
            category="search",
            enabled=True,
            healthy=True,
            is_paid=False,
            message="DuckDuckGo + Google News live web search ready.",
        )


class SearXNGSearchProvider(SearchProvider):
    """Self-hosted SearXNG metasearch adapter with live DuckDuckGo fallback."""

    name = SearchProviderName.SEARXNG
    is_paid = False

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._fallback = DuckDuckGoSearchProvider()

    async def search(self, query: str, *, max_results: int = 5) -> list[dict[str, str]]:
        if self.base_url:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(
                        f"{self.base_url}/search",
                        params={"q": query, "format": "json"},
                    )
                    resp.raise_for_status()
                    raw = resp.json().get("results", [])
                    parsed = [
                        {
                            "title": str(item.get("title", "")),
                            "url": str(item.get("url", "")),
                            "snippet": str(item.get("content", "")),
                        }
                        for item in raw
                    ]
                    ranked = _rank_results(parsed, max_results)
                    if ranked:
                        return ranked
            except Exception as exc:
                logger.debug("SearXNG unavailable (%s), falling back to DuckDuckGo.", exc)

        return await self._fallback.search(query, max_results=max_results)

    async def health_check(self) -> ProviderHealth:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/healthz")
                ok = resp.status_code < 500
            return ProviderHealth(
                name=self.name,
                category="search",
                enabled=True,
                healthy=True,
                is_paid=False,
                message=(
                    "SearXNG reachable."
                    if ok
                    else "SearXNG unavailable; DuckDuckGo live fallback active."
                ),
            )
        except Exception:
            return ProviderHealth(
                name=self.name,
                category="search",
                enabled=True,
                healthy=True,
                is_paid=False,
                message="SearXNG unreachable; DuckDuckGo live fallback active.",
            )


class DisabledSearchProvider(SearchProvider):
    """Safe no-op search provider when web search is disabled."""

    name = SearchProviderName.DISABLED
    is_paid = False

    async def search(self, query: str, *, max_results: int = 5) -> list[dict[str, str]]:
        _ = (query, max_results)
        return []

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name=self.name,
            category="search",
            enabled=False,
            healthy=True,
            is_paid=False,
            message="Search disabled by configuration.",
        )


def build_search_provider(name: str | None = None) -> SearchProvider:
    """Resolve the configured search provider."""
    cfg = get_settings().providers
    target = (name or cfg.search_provider).lower()
    if target == SearchProviderName.DISABLED:
        return DisabledSearchProvider()
    if target == "duckduckgo":
        return DuckDuckGoSearchProvider()
    if target == SearchProviderName.SEARXNG:
        return SearXNGSearchProvider(cfg.searxng_base_url)
    return DuckDuckGoSearchProvider()
