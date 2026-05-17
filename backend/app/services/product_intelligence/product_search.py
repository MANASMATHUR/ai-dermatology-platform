from __future__ import annotations

import asyncio
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from backend.app.core.config import settings
from backend.app.services.product_intelligence.ingredient_parser import ingredient_quality_score, parse_ingredients_text
from backend.app.services.product_intelligence.product_page_parser import ParsedProductPage, parse_product_page
from backend.app.services.product_intelligence.url_safety import URLSafetyError, fetch_public_html, validate_public_url


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str | None = None


@dataclass(slots=True)
class IngredientSearchMatch:
    parsed_page: ParsedProductPage
    ingredients: list[str]
    matched_query: str
    score: float
    ingredient_quality_score: float = 0.0


class ProductSearchProvider:
    async def search(self, query: str) -> list[SearchResult]:
        raise NotImplementedError


class EmptySearchProvider(ProductSearchProvider):
    async def search(self, query: str) -> list[SearchResult]:
        return []


class BraveSearchProvider(ProductSearchProvider):
    async def search(self, query: str) -> list[SearchResult]:
        api_key = settings.SEARCH_API_KEY
        if not api_key:
            return []
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": query, "count": settings.SEARCH_MAX_RESULTS}
        )
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        )
        return await asyncio.to_thread(_fetch_search_api_results, request, ("web", "results"))


class SerpApiSearchProvider(ProductSearchProvider):
    async def search(self, query: str) -> list[SearchResult]:
        api_key = settings.SEARCH_API_KEY
        if not api_key:
            return []
        url = "https://serpapi.com/search.json?" + urllib.parse.urlencode(
            {"q": query, "api_key": api_key, "num": settings.SEARCH_MAX_RESULTS}
        )
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        return await asyncio.to_thread(_fetch_search_api_results, request, ("organic_results",))


class SerperSearchProvider(ProductSearchProvider):
    async def search(self, query: str) -> list[SearchResult]:
        api_key = settings.SEARCH_API_KEY
        if not api_key:
            return []
        request = urllib.request.Request(
            "https://google.serper.dev/search",
            data=json.dumps({"q": query, "num": settings.SEARCH_MAX_RESULTS}).encode("utf-8"),
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-API-KEY": api_key,
            },
            method="POST",
        )
        return await asyncio.to_thread(_fetch_search_api_results, request, ("organic",))


class TavilySearchProvider(ProductSearchProvider):
    async def search(self, query: str) -> list[SearchResult]:
        api_key = settings.SEARCH_API_KEY
        if not api_key:
            return []
        request = urllib.request.Request(
            "https://api.tavily.com/search",
            data=json.dumps(
                {
                    "api_key": api_key,
                    "query": query,
                    "max_results": settings.SEARCH_MAX_RESULTS,
                    "search_depth": "basic",
                }
            ).encode("utf-8"),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="POST",
        )
        return await asyncio.to_thread(_fetch_search_api_results, request, ("results",))


SUPPORTED_SEARCH_PROVIDERS = {"brave", "serpapi", "serp_api", "serper", "tavily"}


def get_search_provider() -> ProductSearchProvider:
    provider = settings.SEARCH_API_PROVIDER.lower().strip()
    if provider == "brave":
        return BraveSearchProvider()
    if provider in {"serpapi", "serp_api"}:
        return SerpApiSearchProvider()
    if provider == "serper":
        return SerperSearchProvider()
    if provider == "tavily":
        return TavilySearchProvider()
    return EmptySearchProvider()


def search_is_configured() -> bool:
    provider = settings.SEARCH_API_PROVIDER.lower().strip()
    return bool(provider in SUPPORTED_SEARCH_PROVIDERS and settings.SEARCH_API_KEY.strip())


async def find_ingredients_online(
    *,
    product_name: str,
    brand: str | None,
    source_domain: str | None,
) -> IngredientSearchMatch | None:
    provider = get_search_provider()
    queries = _build_queries(product_name, brand)
    best: IngredientSearchMatch | None = None
    for query in queries:
        results = await provider.search(query)
        for result in results[: settings.SEARCH_MAX_RESULTS]:
            try:
                validate_public_url(result.url)
                page_html, final_url, _ = await asyncio.to_thread(fetch_public_html, result.url)
            except (URLSafetyError, OSError, ValueError):
                continue
            parsed = parse_product_page(page_html, final_url)
            ingredients = parse_ingredients_text(parsed.ingredients_text)
            quality = ingredient_quality_score(ingredients)
            score = _candidate_score(
                result=result,
                parsed=parsed,
                ingredients=ingredients,
                product_name=product_name,
                brand=brand,
                source_domain=source_domain,
                ingredient_quality=quality,
            )
            if ingredients and score > 0:
                candidate = IngredientSearchMatch(
                    parsed_page=parsed,
                    ingredients=ingredients,
                    matched_query=query,
                    score=score,
                    ingredient_quality_score=quality,
                )
                if best is None or candidate.score > best.score:
                    best = candidate
        if best and best.score >= 0.75:
            return best
    return best


async def search_product_analyses(
    *,
    query: str,
    country: str | None = None,
    max_results: int | None = None,
) -> list[IngredientSearchMatch]:
    provider = get_search_provider()
    limit = max(1, min(max_results or settings.SEARCH_MAX_RESULTS, settings.SEARCH_MAX_RESULTS, 10))
    best_by_signature: dict[str, IngredientSearchMatch] = {}
    best_by_domain: dict[str, IngredientSearchMatch] = {}
    for search_query in _build_typed_queries(query, country):
        results = await provider.search(search_query)
        for result in results[:limit]:
            try:
                validate_public_url(result.url)
                page_html, final_url, _ = await asyncio.to_thread(fetch_public_html, result.url)
            except (URLSafetyError, OSError, ValueError):
                continue
            parsed = parse_product_page(page_html, final_url)
            ingredients = parse_ingredients_text(parsed.ingredients_text)
            if not ingredients:
                continue
            quality = ingredient_quality_score(ingredients)
            score = _candidate_score(
                result=result,
                parsed=parsed,
                ingredients=ingredients,
                product_name=query,
                brand=parsed.brand,
                source_domain=None,
                ingredient_quality=quality,
            )
            if score <= 0:
                continue
            candidate = IngredientSearchMatch(
                parsed_page=parsed,
                ingredients=ingredients,
                matched_query=search_query,
                score=score,
                ingredient_quality_score=quality,
            )
            key = _dedupe_key(candidate)
            existing = best_by_signature.get(key)
            if existing is None or candidate.score > existing.score:
                best_by_signature[key] = candidate
                domain = _registrable_domain(parsed.source_domain)
                domain_existing = best_by_domain.get(domain)
                if domain_existing is None or candidate.score > domain_existing.score:
                    best_by_domain[domain] = candidate
        if len(best_by_signature) >= limit * 2:
            break
    domain_best = sorted(best_by_domain.values(), key=lambda item: item.score, reverse=True)
    remaining = [
        item
        for item in sorted(best_by_signature.values(), key=lambda item: item.score, reverse=True)
        if item not in domain_best
    ]
    return (domain_best + remaining)[:limit]


def _fetch_search_api_results(request: urllib.request.Request, result_path: tuple[str, ...]) -> list[SearchResult]:
    with urllib.request.urlopen(request, timeout=8) as response:  # noqa: S310 - URL is fixed provider API.
        payload = json.loads(response.read(256_000).decode("utf-8", errors="ignore"))
    node: Any = payload
    for key in result_path:
        node = node.get(key, {}) if isinstance(node, dict) else {}
    results = node if isinstance(node, list) else []
    out: list[SearchResult] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link")
        title = item.get("title") or item.get("name")
        if isinstance(url, str) and isinstance(title, str):
            out.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=item.get("description") or item.get("snippet") or item.get("content"),
                )
            )
    return out


def _build_queries(product_name: str, brand: str | None) -> list[str]:
    base = f"{brand} {product_name}".strip() if brand else product_name
    queries = [
        f"{base} ingredients",
        f"{base} full ingredients",
        f"{base} INCI",
        f"{product_name} official ingredients",
        f"{product_name} ingredient list",
    ]
    return list(dict.fromkeys(queries))


def _build_typed_queries(query: str, country: str | None) -> list[str]:
    base_queries = [
        f"{query} ingredients",
        f"{query} full ingredients",
        f"{query} INCI",
        f"{query} official",
        f"{query} review ingredients",
    ]
    country_hints: list[str] = []
    if (country or "").upper() == "IN":
        country_hints = [
            f"{query} ingredients India",
            f"{query} Nykaa ingredients",
            f"{query} Purplle ingredients",
            f"{query} Myntra ingredients",
            f"{query} Flipkart ingredients",
            f"{query} Meesho ingredients",
        ]
    return list(dict.fromkeys(base_queries + country_hints))


def _candidate_score(
    *,
    result: SearchResult,
    parsed: ParsedProductPage,
    ingredients: list[str],
    product_name: str,
    brand: str | None,
    source_domain: str | None,
    ingredient_quality: float,
) -> float:
    text = f"{result.title} {result.snippet or ''} {parsed.product_name or ''} {parsed.page_title or ''}".lower()
    product_tokens = [token for token in product_name.lower().split() if len(token) > 3]
    product_hits = sum(1 for token in product_tokens if token in text)
    brand_hit = bool(brand and brand.lower() in text)
    if product_tokens and product_hits == 0 and not brand_hit:
        return 0.0
    score = min(product_hits / max(len(product_tokens), 1), 1.0) * 0.35
    if brand_hit:
        score += 0.2
    if ingredients:
        score += 0.22 + min(len(ingredients), 30) / 120 + ingredient_quality * 0.25
        if len(ingredients) < 5:
            score -= 0.25
    if "ingredient" in text or "inci" in text:
        score += 0.1
    score += _source_rank_bonus(parsed.source_domain, source_domain, brand)
    score -= _ingredient_noise_penalty(ingredients)
    if product_tokens and product_hits == 0:
        score -= 0.35
    return max(0.0, min(score, 1.0))


def _registrable_domain(domain: str) -> str:
    parts = domain.lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else domain.lower()


def _source_rank_bonus(candidate_domain: str | None, source_domain: str | None, brand: str | None) -> float:
    if not candidate_domain:
        return 0.0
    domain = candidate_domain.lower()
    registrable = _registrable_domain(domain)
    marketplace_domains = {
        "amazon.com",
        "amazon.in",
        "ebay.com",
        "walmart.com",
        "target.com",
    }
    reputable_retailers = {
        "sephora.com",
        "ulta.com",
        "dermstore.com",
        "lookfantastic.com",
        "cultbeauty.com",
        "skinstore.com",
    }
    ingredient_databases = {
        "incidecoder.com",
        "skinsort.com",
        "cosdna.com",
        "ewg.org",
    }
    if source_domain and registrable == _registrable_domain(source_domain):
        return 0.18
    if brand:
        brand_token = "".join(ch for ch in brand.lower() if ch.isalnum())
        domain_token = "".join(ch for ch in registrable.split(".")[0] if ch.isalnum())
        if brand_token and (brand_token in domain_token or domain_token in brand_token):
            return 0.16
    if registrable in reputable_retailers:
        return 0.1
    if registrable in ingredient_databases:
        return 0.18
    if registrable in marketplace_domains:
        return -0.08
    return 0.0


def _ingredient_noise_penalty(ingredients: list[str]) -> float:
    if not ingredients:
        return 0.4
    noisy = 0
    phrases = ("great for", "why we love", "copyright", "shop now", "what to expect", "add to cart")
    for ingredient in ingredients:
        normalized = ingredient.lower()
        if any(phrase in normalized for phrase in phrases) or len(normalized.split()) > 8:
            noisy += 1
    return min(noisy / max(len(ingredients), 1), 1.0) * 0.35


def _dedupe_key(match: IngredientSearchMatch) -> str:
    parsed = match.parsed_page
    domain = _registrable_domain(parsed.source_domain)
    product = _normalize_product_key(parsed.product_name or "")
    ingredients = "|".join(sorted({ingredient.lower() for ingredient in match.ingredients[:30]}))
    return f"{domain}:{product}:{ingredients}"


def _normalize_product_key(value: str) -> str:
    return " ".join(token for token in urllib.parse.unquote(value).lower().replace("-", " ").split() if len(token) > 2)
