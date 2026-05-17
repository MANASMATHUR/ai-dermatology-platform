"""Deterministic skincare assistant fallback."""
from __future__ import annotations

from typing import Any

from backend.app.services.assistant.ingredient_rules import ingredient_guidance
from backend.app.services.assistant.routine_rules import routine_conflicts, routine_order_advice

DISCLAIMER = "Skincare guidance only. Not medical advice."
Intent = str

SEVERE_TERMS = (
    "severe pain",
    "bleeding",
    "infection",
    "pus",
    "swelling",
    "swollen",
    "sudden rash",
    "rash around my eyes",
    "eye involvement",
    "fever",
    "burning badly",
)

PRODUCT_STOPWORDS = {
    "do", "you", "recommend", "is", "this", "product", "good", "for", "me", "my",
    "skin", "should", "i", "use", "can", "with", "the", "a", "an", "hey",
}


def action(
    action_type: str,
    label: str,
    *,
    path: str | None = None,
    query: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"type": action_type, "label": label}
    if path:
        out["path"] = path
    if query:
        out["query"] = query
    if payload:
        out["payload"] = payload
    return out


def classify_intent(message: str) -> Intent:
    lower = message.lower().strip()
    normalized = lower.strip(" .!?")
    if normalized in {"hey", "hi", "hello", "hii", "helo"}:
        return "greeting"
    if any(term in lower for term in ("scan my skin", "scan my face", "analyze my skin", "start skin scan", "skin scan", "take photo", "use camera", "scan me")):
        return "scan_request"
    if any(term in lower for term in ("fragrance", "niacinamide", "salicylic", "retinol", "coconut oil", "comedogenic", "ingredient", "parfum", "alcohol denat")):
        return "ingredient_question"
    if any(term in lower for term in ("shelf", "compare my products", "which shelf", "best product from my shelf")):
        return "shelf_question"
    if any(term in lower for term in ("routine", "morning", "night", "tonight", "order", "what should i use")):
        return "routine_request"
    product_markers = ("recommend", "is this product", "good for me", "should i use", "face wash", "cleanser", "serum", "moisturizer", "sunscreen", "mask")
    brand_markers = ("mama", "mamaearth", "earth", "cerave", "biodance", "cetaphil", "cosrx", "ordinary", "minimalist", "dot")
    if any(term in lower for term in product_markers) and any(term in lower for term in brand_markers + product_markers):
        return "product_recommendation"
    return "unknown"


def extract_product_query(message: str) -> str:
    cleaned = message.lower()
    for token in ("do you recommend", "would you recommend", "should i use", "is this product good for me", "good for my skin", "good for me", "?"):
        cleaned = cleaned.replace(token, " ")
    words = [word.strip(" ,.!?") for word in cleaned.split()]
    kept = [word for word in words if word and word not in PRODUCT_STOPWORDS]
    return " ".join(kept).title() if kept else message.strip()


def _base_response(
    intent: Intent,
    answer_text: str,
    *,
    suggested_actions: list[dict[str, Any]] | None = None,
    routine_warnings: list[str] | None = None,
    product_warnings: list[str] | None = None,
    needs_more_info: bool = False,
    follow_up_questions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "success": True,
        "status": "success",
        "intent": intent,
        "answer": f"{answer_text}\n\n{DISCLAIMER}",
        "suggested_actions": suggested_actions or [],
        "routine_warnings": routine_warnings or [],
        "product_warnings": product_warnings or [],
        "needs_more_info": needs_more_info,
        "follow_up_questions": follow_up_questions or [],
        "disclaimer": DISCLAIMER,
    }


def _analysis(latest_scan: dict[str, Any]) -> dict[str, Any]:
    analysis = latest_scan.get("analysis")
    return analysis if isinstance(analysis, dict) else {}


def _score(section: Any) -> float:
    if not isinstance(section, dict):
        return 0.0
    try:
        return float(section.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _severity(section: Any) -> str:
    if not isinstance(section, dict):
        return "unknown"
    return str(section.get("severity") or "unknown")


def _best_shelf_for(query: str, shelf_items: list[Any]) -> list[str]:
    scored: list[tuple[float, str]] = []
    for item in shelf_items:
        if not isinstance(item, dict):
            continue
        product = item.get("product") if isinstance(item.get("product"), dict) else {}
        analysis = item.get("analysis") if isinstance(item.get("analysis"), dict) else {}
        name = str(item.get("product_name") or item.get("name") or product.get("name") or "")
        score = item.get("match_score") if item.get("match_score") is not None else analysis.get("match_score")
        try:
            numeric = float(score)
        except (TypeError, ValueError):
            numeric = -1.0
        if name:
            scored.append((numeric, name))
    scored.sort(reverse=True)
    return [f"{name} ({int(score)}/100)" if score >= 0 else name for score, name in scored[:3]]


def _product_warnings(shelf_items: list[Any], product_context: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    candidates = [product_context, *[item for item in shelf_items if isinstance(item, dict)]]
    for item in candidates:
        text = str(item).lower()
        score = item.get("match_score") if isinstance(item, dict) else None
        verdict = str(item.get("verdict") or item.get("score_label") or "").lower() if isinstance(item, dict) else ""
        if any(term in text for term in ("isopropyl myristate", "coconut oil", "fragrance", "parfum", "alcohol denat")):
            warnings.append("One product has common irritation or acne-prone skin caution flags. Check the ingredient list before using it often.")
        try:
            numeric = float(score)
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None and numeric < 55 or "bad" in verdict or "risky" in verdict:
            name = str(item.get("product_name") or item.get("name") or "This product")
            warnings.append(f"{name} looks risky or poorly matched. I would not make it a daily staple.")
    return list(dict.fromkeys(warnings))


def _scan_advice(analysis: dict[str, Any]) -> list[str]:
    advice: list[str] = []
    acne = _score(analysis.get("acne"))
    pigmentation = _score(analysis.get("pigmentation"))
    oiliness = _score(analysis.get("oiliness"))
    dryness = _score(analysis.get("dryness"))
    redness = _score(analysis.get("redness"))
    if acne > 35:
        advice.append("Your scan has elevated acne-like indicators, so keep products non-comedogenic and avoid heavy layers.")
    if pigmentation > 35:
        advice.append("Your pigmentation-like indicators are elevated, so sunscreen consistency matters more than adding many actives.")
    if oiliness > 35:
        advice.append("Oiliness-like shine is elevated; use lightweight moisturizer rather than skipping moisturizer.")
    if dryness > 35:
        advice.append("Dryness/barrier-like indicators are elevated; prioritize barrier support before strong actives.")
    if redness > 25:
        advice.append("Redness-like indicators are elevated; keep fragrance and harsh exfoliation low.")
    return advice


def answer(payload: dict[str, Any]) -> dict[str, Any]:
    message = str(payload.get("message") or "").strip()
    lower = message.lower()
    intent = classify_intent(message)
    skin_profile = payload.get("skin_profile") if isinstance(payload.get("skin_profile"), dict) else {}
    latest_scan = payload.get("latest_scan") if isinstance(payload.get("latest_scan"), dict) else {}
    shelf_items = payload.get("shelf_items") if isinstance(payload.get("shelf_items"), list) else []
    routine_items = payload.get("routine_items") if isinstance(payload.get("routine_items"), list) else []
    product_context = payload.get("product_context") if isinstance(payload.get("product_context"), dict) else {}

    routine_warnings = routine_conflicts(message, routine_items, skin_profile)
    product_warnings = _product_warnings(shelf_items, product_context)
    suggested_actions: list[dict[str, Any]] = []
    follow_up_questions: list[str] = []

    if any(term in lower for term in SEVERE_TERMS):
        return _base_response(
            intent,
            "Because you mentioned symptoms like pain, swelling, bleeding, infection, sudden rash, or eye-area involvement, do not troubleshoot this with skincare products. Please contact a dermatologist or doctor.",
            suggested_actions=[action("navigate", "Find professional care", path="/dermatologists")],
            routine_warnings=routine_warnings,
            product_warnings=product_warnings,
        )

    if intent == "greeting":
        return _base_response(
            intent,
            "Hey - I can help you scan your skin, check if a product is good or bad for you, build a routine, or explain ingredients.",
            suggested_actions=[
                action("start_scan", "Start skin scan", path="/scan"),
                action("navigate", "Analyze a product", path="/product-analyzer"),
                action("navigate", "Build routine", path="/routine"),
                action("navigate", "Check ingredients", path="/product-analyzer"),
            ],
        )

    if intent == "scan_request":
        return _base_response(
            intent,
            "Yes - start a skin scan with a clear selfie or live camera scan. Use good lighting, remove glasses, and keep your face centered.",
            suggested_actions=[action("start_scan", "Start skin scan", path="/scan")],
        )

    if intent == "product_recommendation":
        product_query = extract_product_query(message)
        if product_context:
            score = product_context.get("match_score")
            verdict = str(product_context.get("score_label") or product_context.get("verdict") or "Unknown")
            try:
                numeric_score = float(score)
            except (TypeError, ValueError):
                numeric_score = None
            if numeric_score is not None:
                recommendation = "recommend" if numeric_score >= 75 else "use with caution" if numeric_score >= 55 else "avoid"
                return _base_response(
                    intent,
                    f"{product_context.get('product_name') or product_query} is a {verdict} match with score {numeric_score:.0f}/100. I would {recommendation} it for your profile based on the available product context.",
                    suggested_actions=[action("product_search", "Re-check in Product Intelligence", path="/product-analyzer", query=product_query)],
                    product_warnings=product_warnings,
                )
        return _base_response(
            intent,
            f"I found the product name: {product_query}. I need the product link or ingredient list to score it accurately for your skin. Open Product Intelligence and analyze it there.",
            suggested_actions=[
                action("product_search", "Analyze product", path="/product-analyzer", query=product_query, payload={"prefill": product_query}),
            ],
            needs_more_info=True,
            follow_up_questions=["Paste the product link or full ingredient list if you want a direct Good/Mixed/Risky/Bad score."],
        )

    good, bad = ingredient_guidance(lower, skin_profile)
    analysis = _analysis(latest_scan)
    scan_advice = _scan_advice(analysis)

    answer_parts: list[str] = []
    concerns = ", ".join(str(c) for c in skin_profile.get("concerns", []) if c) or "your listed concerns"
    skin_type = str(skin_profile.get("skin_type") or skin_profile.get("skinType") or "your skin type")

    if "order" in lower or "routine" in lower or "morning" in lower or "night" in lower:
        answer_parts.append(routine_order_advice())
        if "night" in lower:
            answer_parts.append("At night, keep strong actives separated. Use moisturizer after treatments.")
        if "morning" in lower:
            answer_parts.append("In the morning, sunscreen is the last skincare step.")
        suggested_actions.append(action("navigate", "Review routine", path="/routine"))

    if "niacinamide" in lower and "salicylic" in lower:
        answer_parts.append("Yes, niacinamide and salicylic acid can be used in the same routine, but start slowly. For medium or high sensitivity, use salicylic acid less often and keep moisturizer consistent.")

    if "fragrance" in lower:
        answer_parts.append("Fragrance is not automatically bad for everyone, but it is a clear caution flag for sensitive or redness-prone skin.")
    if "coconut oil" in lower:
        answer_parts.append("Coconut oil is a bad idea for many acne-prone users because it is heavy and can worsen clogged-pore issues.")

    if "shelf" in lower or "best product" in lower or "which product" in lower:
        best = _best_shelf_for(lower, shelf_items)
        if best:
            answer_parts.append(f"From your shelf, I would start with: {', '.join(best)}. Higher match scores are better for your profile.")
        else:
            follow_up_questions.append("Which product names or ingredient lists should I compare?")

    if "pigmentation" in lower and analysis:
        section = analysis.get("pigmentation")
        answer_parts.append(f"Your pigmentation-like score is {_score(section):.0f} ({_severity(section)}). Sunscreen consistency is the first priority; add tone-support actives only if your skin tolerates them.")
    if "oil" in lower and analysis:
        section = analysis.get("oiliness")
        answer_parts.append(f"Your oiliness-like score is {_score(section):.0f} ({_severity(section)}). Lightweight moisturizer and non-greasy sunscreen are better than stripping cleansers.")
    if "acne" in lower and analysis:
        section = analysis.get("acne")
        answer_parts.append(f"Your acne-like score is {_score(section):.0f} ({_severity(section)}). Avoid heavy comedogenic products and do not stack too many actives.")

    if good:
        answer_parts.extend(good)
    if bad:
        answer_parts.extend(bad)

    if not answer_parts:
        if scan_advice:
            answer_parts.extend(scan_advice[:2])
        else:
            answer_parts.append(f"For {skin_type} with {concerns}, keep the routine simple: gentle cleanser, moisturizer, and daily sunscreen. Add only one active at a time.")
        follow_up_questions.append("Share the product name or ingredient list if you want a direct good/bad product call.")

    if routine_warnings:
        answer_parts.append(routine_warnings[0])
    if product_warnings:
        answer_parts.append(product_warnings[0])

    if scan_advice and not any(item in answer_parts for item in scan_advice):
        suggested_actions.extend(action("navigate", item[:40], path="/scan/report") for item in scan_advice[:2])
    suggested_actions.append(action("navigate", "Analyze a product", path="/product-analyzer"))

    return {
        "success": True,
        "status": "success",
        "intent": intent,
        "answer": " ".join(answer_parts[:6]) + f"\n\n{DISCLAIMER}",
        "suggested_actions": suggested_actions[:5],
        "routine_warnings": routine_warnings,
        "product_warnings": product_warnings,
        "needs_more_info": bool(follow_up_questions),
        "follow_up_questions": follow_up_questions[:3],
        "disclaimer": DISCLAIMER,
    }
