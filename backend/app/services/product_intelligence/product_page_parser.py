from __future__ import annotations

import html
import json
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ParsedProductPage:
    product_name: str | None
    brand: str | None
    page_title: str | None
    source_url: str
    source_domain: str
    ingredients_text: str | None
    confidence: float
    image_url: str | None = None
    price: str | None = None
    currency: str | None = None


def parse_product_page(page_html: str, source_url: str) -> ParsedProductPage:
    parsed_url = urllib.parse.urlparse(source_url)
    domain = parsed_url.hostname or ""
    jsonld = _extract_jsonld_product(page_html)
    page_title = _extract_title(page_html)
    url_product_name = _extract_product_name_from_url(parsed_url)
    product_name = (
        _clean_product_text(jsonld.get("name"))
        or _extract_meta_content(page_html, "property", "og:title")
        or page_title
        or _extract_meta_content(page_html, "name", "title")
        or url_product_name
    )
    brand = _clean_product_text(jsonld.get("brand")) or _infer_brand(product_name)
    image_url = _extract_image_url(page_html, jsonld, source_url)
    price, currency = _extract_price(page_html, jsonld)
    ingredients_text = _extract_ingredient_text(page_html)
    confidence = 0.25
    if product_name:
        confidence += 0.25
    if brand:
        confidence += 0.15
    if ingredients_text:
        confidence += 0.35
    return ParsedProductPage(
        product_name=product_name,
        brand=brand,
        page_title=page_title,
        source_url=source_url,
        source_domain=domain,
        ingredients_text=ingredients_text,
        confidence=min(confidence, 1.0),
        image_url=image_url,
        price=price,
        currency=currency,
    )


def _extract_ingredient_text(page_html: str) -> str | None:
    jsonld = _extract_jsonld_product(page_html)
    for key in ("ingredients", "ingredient", "material", "description"):
        value = jsonld.get(key)
        if isinstance(value, list):
            joined = ", ".join(str(item) for item in value if item)
            if _looks_like_ingredients(joined):
                return joined
        if isinstance(value, str) and _looks_like_ingredients(value):
            return value

    text = _clean_text(page_html)
    patterns = [
        r"(?:ingredients|ingredient list|full ingredients|inci|composition|formulation)\s*[:\-]\s*(.{20,1800})",
        r"(?:ingredients|ingredient list|full ingredients|inci|composition|formulation)\s+(.{20,1800})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if not match:
            continue
        candidate = re.split(
            r"\b(?:directions|how to use|warning|about|description|benefits|reviews|shipping|recommended use)\b",
            match.group(1),
            maxsplit=1,
            flags=re.I,
        )[0]
        if _looks_like_ingredients(candidate):
            return candidate.strip(" .:-")
    return None


def _looks_like_ingredients(value: str) -> bool:
    if len(value) < 20:
        return False
    comma_count = value.count(",")
    known_terms = (
        "water",
        "aqua",
        "glycerin",
        "niacinamide",
        "hyaluronic",
        "panthenol",
        "fragrance",
        "parfum",
        "extract",
        "acid",
    )
    return comma_count >= 2 or sum(term in value.lower() for term in known_terms) >= 2


def _extract_title(page_html: str) -> str | None:
    match = re.search(r"<title[^>]*>(.*?)</title>", page_html, flags=re.I | re.S)
    return _clean_product_text(match.group(1)) if match else None


def _extract_jsonld_product(page_html: str) -> dict[str, Any]:
    for match in re.finditer(
        r"<script[^>]+type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
        page_html,
        flags=re.I | re.S,
    ):
        try:
            parsed = json.loads(html.unescape(match.group(1)).strip())
        except json.JSONDecodeError:
            continue
        product = _find_jsonld_product(parsed)
        if product:
            brand = product.get("brand")
            brand_name = brand.get("name") if isinstance(brand, dict) else brand
            return {
                "name": product.get("name"),
                "brand": brand_name,
                "ingredients": product.get("ingredients"),
                "ingredient": product.get("ingredient"),
                "material": product.get("material"),
                "description": product.get("description"),
                "image": product.get("image"),
                "offers": product.get("offers"),
            }
    return {}


def _extract_image_url(page_html: str, jsonld: dict[str, Any], source_url: str) -> str | None:
    image = jsonld.get("image")
    if isinstance(image, list):
        image = next((item for item in image if isinstance(item, str)), None)
    if not isinstance(image, str):
        image = _extract_raw_meta_content(page_html, "property", "og:image")
    if not isinstance(image, str) or not image.strip():
        return None
    return urllib.parse.urljoin(source_url, html.unescape(image.strip()))


def _extract_price(page_html: str, jsonld: dict[str, Any]) -> tuple[str | None, str | None]:
    offers = jsonld.get("offers")
    offer = None
    if isinstance(offers, list):
        offer = next((item for item in offers if isinstance(item, dict)), None)
    elif isinstance(offers, dict):
        offer = offers
    if isinstance(offer, dict):
        price = offer.get("price") or offer.get("lowPrice")
        currency = offer.get("priceCurrency")
        return (
            str(price).strip() if price not in {None, ""} else None,
            str(currency).strip() if currency not in {None, ""} else None,
        )
    amount = _extract_raw_meta_content(page_html, "property", "product:price:amount")
    currency = _extract_raw_meta_content(page_html, "property", "product:price:currency")
    return amount, currency


def _find_jsonld_product(value: Any) -> dict[str, Any] | None:
    if isinstance(value, list):
        for item in value:
            found = _find_jsonld_product(item)
            if found:
                return found
    if not isinstance(value, dict):
        return None
    graph = value.get("@graph")
    if graph:
        found = _find_jsonld_product(graph)
        if found:
            return found
    value_type = value.get("@type")
    types = value_type if isinstance(value_type, list) else [value_type]
    if any(str(item).lower() == "product" for item in types):
        return value
    return None


def _extract_meta_content(page_html: str, attr: str, value: str) -> str | None:
    raw = _extract_raw_meta_content(page_html, attr, value)
    return _clean_product_text(raw) if raw else None


def _extract_raw_meta_content(page_html: str, attr: str, value: str) -> str | None:
    pattern = rf"<meta[^>]+{attr}=[\"']{re.escape(value)}[\"'][^>]+content=[\"']([^\"']+)[\"'][^>]*>"
    match = re.search(pattern, page_html, flags=re.I | re.S)
    if not match:
        pattern = rf"<meta[^>]+content=[\"']([^\"']+)[\"'][^>]+{attr}=[\"']{re.escape(value)}[\"'][^>]*>"
        match = re.search(pattern, page_html, flags=re.I | re.S)
    return html.unescape(match.group(1)).strip() if match else None


def _clean_text(value: str) -> str:
    without_scripts = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", value, flags=re.I | re.S)
    without_tags = re.sub(r"<[^>]+>", " ", without_scripts)
    return re.sub(r"\s+", " ", html.unescape(without_tags)).strip()


def _clean_product_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _clean_text(value)
    cleaned = re.sub(r"^\s*amazon\.[^:]+:\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^\s*buy\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:|")
    cleaned = re.split(r"\s+[-|:]\s+(?:amazon|buy|official|online)\b", cleaned, maxsplit=1, flags=re.I)[0]
    cleaned = re.split(r"\s+(?:for|with)\s+(?:dry|oily|sensitive|normal|combination|all)\s+skin\b", cleaned, maxsplit=1, flags=re.I)[0]
    cleaned = re.split(
        r"\s+[-–—]\s+(?:night face cream|face cream|moisturizer cream|skin care|intensely|hydrates|rejuvenates)\b",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    cleaned = re.split(
        r"\s+\b(?:rejuvenates|hydrates|moisturizes|nourishes|softens|smooths|brightens|refreshes)\b",
        cleaned,
        maxsplit=1,
        flags=re.I,
    )[0]
    if len(cleaned) > 100:
        cleaned = re.split(r"\s+[-–—]\s+", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:|")
    return cleaned[:100] if cleaned else None


def _extract_product_name_from_url(parsed_url: urllib.parse.ParseResult) -> str | None:
    segments = [segment for segment in parsed_url.path.split("/") if segment]
    ignored = {"dp", "gp", "product", "products", "p", "item", "shop", "buy"}
    candidates = [
        segment
        for segment in segments
        if segment.lower() not in ignored
        and not re.fullmatch(r"[A-Z0-9]{8,16}", segment, flags=re.I)
        and not re.fullmatch(r"(?:example|sku|id)[-_]?\w*", segment, flags=re.I)
    ]
    if not candidates:
        return None
    best = max(candidates, key=len)
    decoded = urllib.parse.unquote(best)
    decoded = re.sub(r"[-_]+", " ", decoded)
    decoded = re.sub(r"\s+", " ", decoded).strip()
    if len(decoded) < 3 or not re.search(r"[A-Za-z]", decoded):
        return None
    return _clean_product_text(decoded)


def _infer_brand(product_name: str | None) -> str | None:
    if not product_name:
        return None
    marketplace_match = re.match(r"^(?:Amazon\.[^:]+:\s*)?([A-Z][A-Za-z0-9'&.-]{1,30})\b", product_name)
    if marketplace_match:
        return marketplace_match.group(1)
    separators = (" - ", " | ", " : ")
    for separator in separators:
        first = product_name.split(separator, 1)[0].strip()
        if 2 <= len(first) <= 40 and len(first.split()) <= 4:
            return first
    return None
