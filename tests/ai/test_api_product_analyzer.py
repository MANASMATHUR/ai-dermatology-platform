from __future__ import annotations

import urllib.parse

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


@pytest.mark.asyncio
async def test_analyze_ingredients_endpoint_returns_compatibility():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-ingredients",
            json={
                "product_name": "Test product",
                "ingredients_text": "water, glycerin, collagen, niacinamide, fragrance",
                "skin_profile": {"sensitivity": "medium", "concerns": ["dryness", "pigmentation"]},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["ingredients"]
    assert body["disclaimer"] == "Ingredient-based skincare fit estimate. Not a medical diagnosis."
    assert "glycerin" in body["beneficial_ingredients"]
    assert "niacinamide" in body["beneficial_ingredients"]
    assert body["match_score"] is not None
    assert body["score_label"] in {"Excellent", "Good", "Mixed", "Risky", "Bad"}
    assert body["verdict"] in {"excellent_match", "good_match", "mixed_match", "risky_match", "bad_match"}
    assert "fragrance" in body["irritation_flags"]


def test_ingredient_parser_cleans_noise_and_preserves_numbered_ingredient():
    from backend.app.services.product_intelligence.ingredient_parser import parse_ingredients_text

    parsed = parse_ingredients_text(
        "Water, 1,2-Hexanediol, more] Algin, 1, Why We Love it Great for glow, "
        "Glycerin, Copyright 2026, Niacinamide"
    )

    assert "1,2-Hexanediol" in parsed
    assert "Algin" in parsed
    assert "1" not in parsed
    assert all("why we love" not in item.lower() for item in parsed)
    assert all("copyright" not in item.lower() for item in parsed)


@pytest.mark.asyncio
async def test_analyze_link_endpoint_partial_when_ingredients_not_found(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    monkeypatch.setattr(
        product_analyzer,
        "fetch_public_html",
        lambda url: (
            (
                "<html><head><meta property='og:title' content='Example Brand Hydrating Serum'>"
                "</head><body><p>No inci here.</p></body></html>"
            ),
            url,
            "example.com",
        ),
    )
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: False)
    monkeypatch.setattr(product_analyzer, "find_ingredients_online", _async_none)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "https://example.com/product", "skin_profile": {}},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_manual_ingredients"
    assert body["verdict"] == "unknown"
    assert body["match_score"] is None
    assert body["requires_manual_ingredients"] is True
    assert body["ingredient_extraction_status"] == "manual_required"
    assert body["search_status"] == "not_configured"
    assert body["explanation"] == (
        "Online ingredient search is not configured yet. Paste ingredients manually or configure "
        "SEARCH_API_PROVIDER and SEARCH_API_KEY."
    )
    assert body["ingredient_source"]["confidence"] > 0
    assert body["ingredients"] == []
    assert body["product"]["name"] == "Example Brand Hydrating Serum"


@pytest.mark.asyncio
async def test_analyze_link_cleans_amazon_title_when_manual_required(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    html = """
    <html><head>
    <title>Amazon.com: Obagi Hydrate Luxe Ultra-Rich Moisturizer - Night Face Cream for Dry Skin</title>
    <meta name="description" content="Obagi Hydrate Luxe Ultra-Rich Moisturizer product page">
    </head><body><p>No ingredient list here.</p></body></html>
    """
    monkeypatch.setattr(product_analyzer, "fetch_public_html", lambda url: (html, url, "amazon.com"))
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "https://www.amazon.com/Obagi-Hydrate/dp/example", "skin_profile": {}},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_manual_ingredients"
    assert body["search_status"] == "not_configured"
    assert body["match_score"] is None
    assert body["product"]["brand"] == "Obagi"
    assert body["product"]["name"] == "Obagi Hydrate Luxe Ultra-Rich Moisturizer"


@pytest.mark.asyncio
async def test_analyze_link_reports_searched_not_found_when_configured(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    html = """
    <html><head>
    <title>Amazon.com: Obagi Hydrate Luxe Ultra-Rich Moisturizer - Night Face Cream</title>
    </head><body><p>No ingredient list here.</p></body></html>
    """
    monkeypatch.setattr(product_analyzer, "fetch_public_html", lambda url: (html, url, "amazon.com"))
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: True)
    monkeypatch.setattr(product_analyzer, "find_ingredients_online", _async_none)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "https://www.amazon.com/Obagi-Hydrate/dp/example", "skin_profile": {}},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["search_status"] == "searched_not_found"
    assert body["ingredients"] == []
    assert body["match_score"] is None
    assert body["explanation"] == (
        "We searched online but could not reliably confirm the ingredient list. "
        "Paste ingredients manually to complete analysis."
    )


@pytest.mark.asyncio
async def test_analyze_link_falls_back_to_url_slug_when_page_fetch_fails(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    def fake_fetch(url):  # noqa: ANN001
        raise OSError("blocked")

    monkeypatch.setattr(product_analyzer, "fetch_public_html", fake_fetch)
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={
                "url": "https://www.amazon.com/Obagi-Hydrate-Ultra-Rich-Moisturizer-Rejuvenates/dp/example",
                "skin_profile": {},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["search_status"] == "not_configured"
    assert body["product"]["brand"] == "Obagi"
    assert body["product"]["name"] == "Obagi Hydrate Ultra Rich Moisturizer"
    assert body["match_score"] is None
    assert body["ingredients"] == []


@pytest.mark.asyncio
async def test_analyze_link_rejects_localhost():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "http://127.0.0.1:8000/private", "skin_profile": {}},
        )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_analyze_link_uses_pasted_page_ingredients(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    html = """
    <html><head>
    <script type="application/ld+json">
    {"@type":"Product","name":"Biodance Bio-Collagen Mask","brand":{"name":"Biodance"}}
    </script>
    </head><body>
    Ingredients: Water, Glycerin, Niacinamide, Hyaluronic Acid, Panthenol, Fragrance.
    </body></html>
    """
    monkeypatch.setattr(product_analyzer, "fetch_public_html", lambda url: (html, url, "example.com"))
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={
                "url": "https://example.com/product",
                "skin_profile": {"concerns": ["dryness"], "sensitivity": "medium"},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["ingredient_extraction_status"] == "from_pasted_page"
    assert body["ingredient_source"]["type"] == "pasted_page"
    assert body["match_score"] is not None
    assert "glycerin" in body["beneficial_ingredients"]


@pytest.mark.asyncio
async def test_analyze_link_uses_online_search_when_pasted_page_has_no_ingredients(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer
    from backend.app.services.product_intelligence.product_page_parser import ParsedProductPage
    from backend.app.services.product_intelligence.product_search import IngredientSearchMatch

    html = """
    <html><head>
    <script type="application/ld+json">
    {"@type":"Product","name":"Biodance Bio-Collagen Mask","brand":{"name":"Biodance"}}
    </script>
    </head><body><p>No ingredient list here.</p></body></html>
    """

    async def fake_search(*args, **kwargs):  # noqa: ANN002, ANN003
        parsed_page = ParsedProductPage(
            product_name="Biodance Bio-Collagen Mask",
            brand="Biodance",
            page_title="Biodance Bio-Collagen Mask Ingredients",
            source_url="https://brand.example/biodance-mask",
            source_domain="brand.example",
            ingredients_text="Water, Glycerin, Niacinamide, Panthenol",
            confidence=0.9,
        )
        return IngredientSearchMatch(
            parsed_page=parsed_page,
            ingredients=["Water", "Glycerin", "Niacinamide", "Panthenol"],
            matched_query="Biodance Bio-Collagen Mask ingredients",
            score=0.82,
        )

    monkeypatch.setattr(product_analyzer, "fetch_public_html", lambda url: (html, url, "example.com"))
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: True)
    monkeypatch.setattr(product_analyzer, "find_ingredients_online", fake_search)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "https://example.com/product", "skin_profile": {"concerns": ["dryness"]}},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["ingredient_extraction_status"] == "from_online_search"
    assert body["ingredient_source"]["type"] == "online_search"
    assert body["ingredient_source"]["matched_query"] == "Biodance Bio-Collagen Mask ingredients"
    assert body["ingredient_source"]["confidence"] == 0.82
    assert "glycerin" in body["beneficial_ingredients"]


@pytest.mark.asyncio
async def test_product_search_not_configured(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/search",
            json={"query": "Biodance Bio Collagen Real Deep Mask", "skin_profile": {}, "country": "IN"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["search_status"] == "not_configured"
    assert body["results"] == []


@pytest.mark.asyncio
async def test_product_search_returns_analyzed_results(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer
    from backend.app.services.product_intelligence.product_page_parser import ParsedProductPage
    from backend.app.services.product_intelligence.product_search import IngredientSearchMatch

    async def fake_search_products(*args, **kwargs):  # noqa: ANN002, ANN003
        return [
            IngredientSearchMatch(
                parsed_page=ParsedProductPage(
                    product_name="Biodance Bio Collagen Real Deep Mask",
                    brand="Biodance",
                    page_title="Biodance Bio Collagen Real Deep Mask Ingredients",
                    source_url="https://biodance.example/mask",
                    source_domain="biodance.example",
                    ingredients_text="Water, Glycerin, Niacinamide, Panthenol",
                    confidence=0.9,
                ),
                ingredients=["Water", "Glycerin", "Niacinamide", "Panthenol"],
                matched_query="Biodance Bio Collagen Real Deep Mask ingredients",
                score=0.88,
            )
        ]

    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: True)
    monkeypatch.setattr(product_analyzer, "search_product_analyses", fake_search_products)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/search",
            json={
                "query": "Biodance Bio Collagen Real Deep Mask",
                "skin_profile": {"concerns": ["dryness"], "sensitivity": "medium"},
                "country": "IN",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["search_status"] == "searched_found"
    assert body["results"][0]["ingredient_extraction_status"] == "from_online_search"
    assert body["results"][0]["ingredient_source"]["type"] == "online_search"
    assert body["results"][0]["match_score"] is not None


@pytest.mark.asyncio
async def test_shelf_routine_and_reminder_storage_endpoints():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        shelf_response = await client.post(
            "/api/v1/shelf/items",
            json={"product": {"name": "Mask"}, "analysis": {}, "analysis_status": "pending", "source": "search"},
        )
        routine_response = await client.post(
            "/api/v1/routine/items",
            json={
                "product": {"name": "Mask"},
                "routine_slot": "night",
                "step_type": "mask",
                "frequency": {"type": "weekly", "times": ["21:00"]},
            },
        )
        reminder_response = await client.post(
            "/api/v1/reminders",
            json={
                "title": "Apply mask",
                "message": "Time to apply mask",
                "times": ["21:00"],
                "days": ["fri"],
                "timezone": "Asia/Kolkata",
                "enabled": True,
            },
        )
        shelf_list = await client.get("/api/v1/shelf/items")
        routine_list = await client.get("/api/v1/routine/items")
        reminder_list = await client.get("/api/v1/reminders")

    assert shelf_response.status_code == 200
    assert routine_response.status_code == 200
    assert reminder_response.status_code == 200
    assert shelf_list.json()["items"]
    assert routine_list.json()["items"]
    assert reminder_list.json()["items"]


@pytest.mark.asyncio
async def test_decisive_good_hydration_product():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-ingredients",
            json={
                "product_name": "Barrier serum",
                "brand": "Test",
                "ingredients_text": "Water, Glycerin, Panthenol, Niacinamide, Allantoin, Hydrolyzed Hyaluronic Acid",
                "skin_profile": {"concerns": ["dryness", "aging"], "sensitivity": "medium"},
            },
        )

    body = response.json()
    assert body["match_score"] >= 80
    assert body["score_label"] in {"Good", "Excellent"}
    assert body["top_reasons_good"]
    assert body["top_reasons_bad"] == [] or len(body["top_reasons_bad"]) <= 1


@pytest.mark.asyncio
async def test_decisive_sensitive_skin_bad_product():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-ingredients",
            json={
                "product_name": "Irritating toner",
                "brand": "Test",
                "ingredients_text": "Water, Alcohol Denat, Fragrance, Peppermint Oil, Menthol, Salicylic Acid",
                "skin_profile": {"concerns": ["redness"], "sensitivity": "high"},
            },
        )

    body = response.json()
    assert body["match_score"] <= 45
    assert body["score_label"] in {"Risky", "Bad"}
    assert body["top_reasons_bad"]


@pytest.mark.asyncio
async def test_decisive_acne_prone_bad_product():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-ingredients",
            json={
                "product_name": "Heavy balm",
                "brand": "Test",
                "ingredients_text": "Coconut Oil, Cocoa Butter, Isopropyl Myristate, Fragrance",
                "skin_profile": {"concerns": ["acne"], "skin_type": "oily", "sensitivity": "medium"},
            },
        )

    body = response.json()
    assert body["match_score"] <= 40
    assert body["score_label"] in {"Bad", "Risky"}
    assert body["comedogenic_flags"]


@pytest.mark.asyncio
async def test_decisive_missing_ingredients_unknown(monkeypatch):
    import backend.app.api.v1.product_analyzer as product_analyzer

    monkeypatch.setattr(
        product_analyzer,
        "fetch_public_html",
        lambda url: (
            "<html><head><title>Example Product</title></head><body>No ingredient list.</body></html>",
            url,
            "example.com",
        ),
    )
    monkeypatch.setattr(product_analyzer, "validate_public_url", lambda url: urllib.parse.urlparse(url))
    monkeypatch.setattr(product_analyzer, "search_is_configured", lambda: False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/products/analyze-link",
            json={"url": "https://example.com/no-ingredients", "skin_profile": {}},
        )

    body = response.json()
    assert body["match_score"] is None
    assert body["score_label"] == "Unknown"
    assert body["verdict"] == "unknown"


async def _async_none(*args, **kwargs):  # noqa: ANN002, ANN003
    return None


@pytest.mark.asyncio
async def test_brave_search_provider_uses_configured_api_contract(monkeypatch):
    from backend.app.services.product_intelligence import product_search

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):  # noqa: ANN002
            return False

        def read(self, _size):  # noqa: ANN001
            return (
                b'{"web":{"results":[{"title":"Biodance Bio-Collagen Mask Ingredients",'
                b'"url":"https://biodance.com/product","description":"Full ingredients"}]}}'
            )

    def fake_urlopen(request, timeout):  # noqa: ANN001
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(product_search.settings, "SEARCH_API_PROVIDER", "brave")
    monkeypatch.setattr(product_search.settings, "SEARCH_API_KEY", "test-key")
    monkeypatch.setattr(product_search.settings, "SEARCH_MAX_RESULTS", 5)
    monkeypatch.setattr(product_search.urllib.request, "urlopen", fake_urlopen)

    provider = product_search.get_search_provider()
    results = await provider.search("Biodance Bio-Collagen Mask ingredients")

    assert isinstance(provider, product_search.BraveSearchProvider)
    assert captured["url"].startswith("https://api.search.brave.com/res/v1/web/search?")
    assert "q=Biodance+Bio-Collagen+Mask+ingredients" in captured["url"]
    assert "count=5" in captured["url"]
    assert captured["headers"]["Accept"] == "application/json"
    assert captured["headers"]["X-subscription-token"] == "test-key"
    assert captured["timeout"] == 8
    assert results == [
        product_search.SearchResult(
            title="Biodance Bio-Collagen Mask Ingredients",
            url="https://biodance.com/product",
            snippet="Full ingredients",
        )
    ]
