from __future__ import annotations

from backend.app.services.product_intelligence.product_page_parser import ParsedProductPage, parse_product_page


def parse_marketplace_or_product_page(page_html: str, source_url: str) -> ParsedProductPage:
    """Parse marketplace, retailer, Shopify, and brand product pages.

    The generic parser already prioritizes JSON-LD Product, OpenGraph, title tags,
    URL slugs, and ingredient-nearby visible text. This wrapper gives callers a
    stable domain-specific entry point without duplicating brittle marketplace
    scraping rules.
    """

    return parse_product_page(page_html, source_url)
