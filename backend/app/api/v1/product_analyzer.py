from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.product_intelligence.ingredient_parser import parse_ingredients_text
from backend.app.services.product_intelligence.product_intelligence_service import (
    build_analysis_response,
    build_search_result,
    manual_required_response,
)
from backend.app.services.product_intelligence.product_matcher import DISCLAIMER
from backend.app.services.product_intelligence.product_page_parser import parse_product_page
from backend.app.services.product_intelligence.product_search import (
    find_ingredients_online,
    search_is_configured,
    search_product_analyses,
)
from backend.app.services.product_intelligence.url_safety import (
    MAX_URL_LENGTH,
    URLSafetyError,
    fetch_public_html,
    parse_url_for_metadata,
    validate_public_url,
)

router = APIRouter(prefix="/api/v1/products", tags=["product-analyzer"])
shelf_router = APIRouter(prefix="/api/v1/shelf", tags=["shelf"])
routine_router = APIRouter(prefix="/api/v1/routine", tags=["routine"])
reminder_router = APIRouter(prefix="/api/v1/reminders", tags=["reminders"])

_SHELF_ITEMS: dict[str, dict[str, Any]] = {}
_ROUTINE_ITEMS: dict[str, dict[str, Any]] = {}
_REMINDERS: dict[str, dict[str, Any]] = {}


class AnalyzeLinkRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=MAX_URL_LENGTH)
    skin_profile: dict[str, Any] = Field(default_factory=dict)


class AnalyzeIngredientsRequest(BaseModel):
    product_name: str | None = None
    brand: str | None = None
    ingredients_text: str = Field(..., min_length=1, max_length=20_000)
    skin_profile: dict[str, Any] = Field(default_factory=dict)


class ProductSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    skin_profile: dict[str, Any] = Field(default_factory=dict)
    country: str | None = Field(default=None, max_length=2)
    max_results: int = Field(default=5, ge=1, le=10)


class ShelfItemRequest(BaseModel):
    product: dict[str, Any] = Field(default_factory=dict)
    analysis: dict[str, Any] = Field(default_factory=dict)
    analysis_status: str = "pending"
    source: str = "manual"


class RoutineItemRequest(BaseModel):
    product_id: str | None = None
    product: dict[str, Any] = Field(default_factory=dict)
    routine_slot: str = "as_needed"
    step_type: str = "other"
    frequency: dict[str, Any] = Field(default_factory=dict)
    usage_instructions: str | None = None
    safety_notes: list[str] = Field(default_factory=list)


class ReminderRequest(BaseModel):
    routine_item_id: str | None = None
    product_id: str | None = None
    title: str
    message: str | None = None
    times: list[str] = Field(default_factory=list)
    days: list[str] = Field(default_factory=list)
    timezone: str = "UTC"
    enabled: bool = True


@router.post("/analyze-link")
async def analyze_product_link(payload: AnalyzeLinkRequest) -> dict[str, Any]:
    try:
        parsed_url = validate_public_url(payload.url)
        page_html, final_url, source_domain = fetch_public_html(parsed_url.geturl())
    except URLSafetyError as exc:
        if "could not be resolved" not in str(exc):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        parsed_url = parse_url_for_metadata(payload.url)
        page_html = ""
        final_url = parsed_url.geturl()
        source_domain = parsed_url.hostname or ""
    except Exception:
        parsed_url = parse_url_for_metadata(payload.url)
        page_html = ""
        final_url = parsed_url.geturl()
        source_domain = parsed_url.hostname or ""

    parsed_page = parse_product_page(page_html, final_url)
    ingredients = parse_ingredients_text(parsed_page.ingredients_text)
    if ingredients:
        return _analysis_response(
            product_name=parsed_page.product_name,
            brand=parsed_page.brand,
            source_url=final_url,
            source_domain=source_domain or parsed_page.source_domain,
            image_url=parsed_page.image_url,
            price=parsed_page.price,
            currency=parsed_page.currency,
            ingredients=ingredients,
            skin_profile=payload.skin_profile,
            extraction_status="from_pasted_page",
            search_status="not_needed",
            ingredient_source={
                "type": "pasted_page",
                "url": final_url,
                "domain": source_domain or parsed_page.source_domain,
                "confidence": parsed_page.confidence,
                "matched_query": None,
            },
        )

    if parsed_page.product_name:
        search_configured = search_is_configured()
        search_match = None
        search_failed = False
        if search_configured:
            try:
                search_match = await find_ingredients_online(
                    product_name=parsed_page.product_name,
                    brand=parsed_page.brand,
                    source_domain=source_domain or parsed_page.source_domain,
                )
            except Exception:
                search_failed = True
        if search_match:
            search_page = search_match.parsed_page
            return _analysis_response(
                product_name=parsed_page.product_name or search_page.product_name,
                brand=parsed_page.brand or search_page.brand,
                source_url=final_url,
                source_domain=source_domain or parsed_page.source_domain,
                image_url=parsed_page.image_url or search_page.image_url,
                price=parsed_page.price or search_page.price,
                currency=parsed_page.currency or search_page.currency,
                ingredients=search_match.ingredients,
                skin_profile=payload.skin_profile,
                extraction_status="from_online_search",
                search_status="searched_found",
                ingredient_source={
                    "type": "online_search",
                    "url": search_page.source_url,
                    "domain": search_page.source_domain,
                    "confidence": round(search_match.score, 3),
                    "matched_query": search_match.matched_query,
                },
            )
    else:
        search_configured = search_is_configured()
        search_failed = False

    return _manual_required_response(
        product_name=parsed_page.product_name,
        brand=parsed_page.brand,
        source_url=final_url,
        source_domain=source_domain or parsed_page.source_domain,
        image_url=parsed_page.image_url,
        price=parsed_page.price,
        currency=parsed_page.currency,
        ingredient_extraction_status="manual_required",
        explanation=_manual_explanation(
            "failed" if search_failed else "not_configured" if not search_configured else "not_found"
        ),
        source_confidence=parsed_page.confidence,
        search_status="failed" if search_failed else "not_configured" if not search_configured else "not_found",
    )


@router.post("/search")
async def search_products(payload: ProductSearchRequest) -> dict[str, Any]:
    if not search_is_configured():
        return {
            "success": True,
            "status": "needs_manual_ingredients",
            "query": payload.query,
            "search_status": "not_configured",
            "results": [],
            "explanation": _manual_explanation("not_configured"),
            "disclaimer": DISCLAIMER,
        }
    try:
        matches = await search_product_analyses(
            query=payload.query,
            country=payload.country,
            max_results=payload.max_results,
        )
    except Exception:
        return {
            "success": True,
            "status": "needs_manual_ingredients",
            "query": payload.query,
            "search_status": "failed",
            "results": [],
            "explanation": _manual_explanation("failed"),
            "disclaimer": DISCLAIMER,
        }
    if not matches:
        return {
            "success": True,
            "status": "needs_manual_ingredients",
            "query": payload.query,
            "search_status": "searched_not_found",
            "results": [],
            "explanation": _manual_explanation("not_found"),
            "disclaimer": DISCLAIMER,
        }
    results = [build_search_result(match=match, skin_profile=payload.skin_profile) for match in matches]
    return {
        "success": True,
        "status": "success",
        "query": payload.query,
        "search_status": "searched_found",
        "primary_result": results[0] if results else None,
        "results": results,
        "disclaimer": DISCLAIMER,
    }


@router.post("/analyze-ingredients")
async def analyze_product_ingredients(payload: AnalyzeIngredientsRequest) -> dict[str, Any]:
    ingredients = parse_ingredients_text(payload.ingredients_text)
    return _analysis_response(
        product_name=payload.product_name,
        brand=payload.brand,
        source_url=None,
        source_domain=None,
        image_url=None,
        price=None,
        currency=None,
        ingredients=ingredients,
        skin_profile=payload.skin_profile,
        extraction_status="manual",
        search_status="not_needed",
        ingredient_source={
            "type": "manual",
            "url": None,
            "domain": None,
            "confidence": 1.0 if ingredients else 0.0,
            "matched_query": None,
        },
    )


def _analysis_response(
    *,
    product_name: str | None,
    brand: str | None,
    source_url: str | None,
    source_domain: str | None,
    image_url: str | None,
    price: str | None,
    currency: str | None,
    ingredients: list[str],
    skin_profile: dict[str, Any],
    extraction_status: str,
    search_status: str,
    ingredient_source: dict[str, Any],
) -> dict[str, Any]:
    return build_analysis_response(
        product_name=product_name,
        brand=brand,
        source_url=source_url,
        source_domain=source_domain,
        image_url=image_url,
        price=price,
        currency=currency,
        ingredients=ingredients,
        skin_profile=skin_profile,
        extraction_status=extraction_status,
        search_status=search_status,
        ingredient_source=ingredient_source,
    )


def _manual_required_response(
    *,
    product_name: str | None,
    brand: str | None,
    source_url: str,
    source_domain: str,
    ingredient_extraction_status: str,
    explanation: str,
    source_confidence: float,
    search_status: str = "not_found",
    image_url: str | None = None,
    price: str | None = None,
    currency: str | None = None,
) -> dict[str, Any]:
    response = manual_required_response(
        product_name=product_name,
        brand=brand,
        source_url=source_url,
        source_domain=source_domain or None,
        image_url=image_url,
        price=price,
        currency=currency,
        explanation=explanation,
        source_confidence=source_confidence,
        search_status=search_status,
    )
    response["ingredient_extraction_status"] = ingredient_extraction_status
    return response


def _manual_explanation(search_status: str) -> str:
    if search_status == "not_configured":
        return (
            "Online ingredient search is not configured yet. Paste ingredients manually or configure "
            "SEARCH_API_PROVIDER and SEARCH_API_KEY."
        )
    if search_status == "failed":
        return "Online ingredient search could not be completed safely. Paste ingredients manually to complete analysis."
    return "We searched online but could not reliably confirm the ingredient list. Paste ingredients manually to complete analysis."


def _stored_item(payload: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {"id": str(uuid4()), "created_at": now, "updated_at": now, **payload}


@shelf_router.post("/items")
async def create_shelf_item(payload: ShelfItemRequest) -> dict[str, Any]:
    item = _stored_item(payload.model_dump())
    _SHELF_ITEMS[item["id"]] = item
    return {"success": True, "status": "success", "item": item}


@shelf_router.get("/items")
async def list_shelf_items() -> dict[str, Any]:
    return {"success": True, "status": "success", "items": list(_SHELF_ITEMS.values())}


@shelf_router.delete("/items/{item_id}")
async def delete_shelf_item(item_id: str) -> dict[str, Any]:
    _SHELF_ITEMS.pop(item_id, None)
    return {"success": True, "status": "deleted", "item_id": item_id}


@routine_router.post("/items")
async def create_routine_item(payload: RoutineItemRequest) -> dict[str, Any]:
    item = _stored_item(payload.model_dump())
    _ROUTINE_ITEMS[item["id"]] = item
    return {"success": True, "status": "success", "item": item}


@routine_router.get("/items")
async def list_routine_items() -> dict[str, Any]:
    return {"success": True, "status": "success", "items": list(_ROUTINE_ITEMS.values())}


@reminder_router.post("")
@reminder_router.post("/")
async def create_reminder(payload: ReminderRequest) -> dict[str, Any]:
    item = _stored_item(payload.model_dump())
    _REMINDERS[item["id"]] = item
    return {"success": True, "status": "success", "item": item}


@reminder_router.get("")
@reminder_router.get("/")
async def list_reminders() -> dict[str, Any]:
    return {"success": True, "status": "success", "items": list(_REMINDERS.values())}


@reminder_router.patch("/{reminder_id}")
async def update_reminder(reminder_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    current = _REMINDERS.get(reminder_id)
    if not current:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    current.update(payload)
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    return {"success": True, "status": "success", "item": current}


@reminder_router.delete("/{reminder_id}")
async def delete_reminder(reminder_id: str) -> dict[str, Any]:
    _REMINDERS.pop(reminder_id, None)
    return {"success": True, "status": "deleted", "item_id": reminder_id}
