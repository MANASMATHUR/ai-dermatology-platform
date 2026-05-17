from __future__ import annotations

import html
import re

BOILERPLATE = {
    "ingredients",
    "ingredient list",
    "full ingredients",
    "inci",
    "composition",
    "formulation",
}

VALID_SHORT_INGREDIENTS = {"bht", "bha", "bha", "tea", "dea", "mea", "pca", "peg", "ppg"}
MARKETING_PHRASES = (
    "great for",
    "why we love it",
    "what to expect",
    "for overnight use",
    "copyright",
    "add to cart",
    "customer reviews",
    "how to use",
    "directions",
    "shipping",
    "return policy",
    "sign up",
    "more]",
    "read more",
    "shop now",
    "you may also like",
)
KNOWN_INGREDIENT_WORDS = (
    "acid",
    "alcohol",
    "algin",
    "allantoin",
    "aqua",
    "betaine",
    "butylene",
    "caprylyl",
    "carbomer",
    "ceramide",
    "chloride",
    "citrate",
    "dimethicone",
    "extract",
    "fragrance",
    "glycerin",
    "glycol",
    "hyaluronate",
    "hydroxide",
    "niacinamide",
    "panthenol",
    "parfum",
    "phenoxyethanol",
    "polymer",
    "silica",
    "sodium",
    "squalane",
    "tocopherol",
    "water",
)


def parse_ingredients_text(value: str | None) -> list[str]:
    if not value:
        return []
    normalized = html.unescape(value)
    normalized = re.sub(r"\bmore\]\s*", " ", normalized, flags=re.I)
    normalized = re.sub(r"\[(?:read\s+)?more\]", " ", normalized, flags=re.I)
    normalized = re.sub(r"(?<=\d),(?=\d)", "<COMMA>", normalized)
    normalized = normalized.replace("•", ",").replace(";", ",").replace("\n", ",")
    normalized = re.sub(r"\([^)]*(?:may contain|contains|free from|warning)[^)]*\)", " ", normalized, flags=re.I)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    parts = [part.replace("<COMMA>", ",").strip(" .:-[](){}") for part in normalized.split(",")]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        normalized_part = cleaned.lower()
        cleaned = re.sub(r"^(?:more\]\s*)+", "", cleaned, flags=re.I).strip()
        normalized_part = cleaned.lower()
        if not _is_valid_ingredient_candidate(cleaned):
            continue
        if not cleaned or len(cleaned) > 90 or normalized_part in BOILERPLATE:
            continue
        if _is_boilerplate_fragment(normalized_part):
            continue
        if normalized_part not in seen:
            out.append(cleaned)
            seen.add(normalized_part)
    return out


def ingredient_quality_score(ingredients: list[str]) -> float:
    if not ingredients:
        return 0.0
    valid_count = sum(1 for item in ingredients if _looks_like_inci(item))
    noise_count = sum(1 for item in ingredients if _is_boilerplate_fragment(item.lower()))
    count_score = min(len(ingredients) / 20, 1.0) * 0.35
    validity_score = (valid_count / max(len(ingredients), 1)) * 0.5
    noise_penalty = (noise_count / max(len(ingredients), 1)) * 0.4
    return max(0.0, min(1.0, count_score + validity_score + 0.15 - noise_penalty))


def normalize_ingredient(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower()).strip()


def _is_valid_ingredient_candidate(value: str) -> bool:
    normalized = value.lower().strip()
    if not normalized or normalized in BOILERPLATE:
        return False
    if len(normalized) < 3 and normalized not in VALID_SHORT_INGREDIENTS:
        return False
    if normalized.isdigit():
        return False
    if _is_boilerplate_fragment(normalized):
        return False
    word_count = len(re.findall(r"[A-Za-z0-9-]+", value))
    if word_count > 8 and not _looks_like_inci(value):
        return False
    if len(value) > 90:
        return False
    return True


def _looks_like_inci(value: str) -> bool:
    normalized = value.lower()
    if re.search(r"\b\d,\d-[a-z]", normalized):
        return True
    if any(word in normalized for word in KNOWN_INGREDIENT_WORDS):
        return True
    words = re.findall(r"[a-z][a-z0-9-]+", normalized)
    return 1 <= len(words) <= 5 and not any(phrase in normalized for phrase in MARKETING_PHRASES)


def _is_boilerplate_fragment(value: str) -> bool:
    blocked = (
        "for external use",
        "patch test",
        "stop use",
        "directions",
        "how to use",
        "warning",
        "benefits",
        "description",
        "customer reviews",
        "add to cart",
        "ships from",
        *MARKETING_PHRASES,
    )
    return any(fragment in value for fragment in blocked)
