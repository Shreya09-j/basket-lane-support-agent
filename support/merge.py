"""Conservative merger combining deterministic rule outputs with LLM extractions.

Rules remain the authority: the LLM can only fill missing fields (never overriding
clear rule intents or lowering safety/escalation flags), and any LLM-extracted
order ID or amount must literally appear in the customer's normalised text.
"""
from __future__ import annotations

import math
import re
from typing import Any

from support.policy import canonical_order_id
from support.understanding import _ORDER_ID_RE, _normalize

_NUMBER_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_VALID_FILL_INTENTS = frozenset({"track", "refund", "human"})


def needs_llm(rules: dict[str, Any]) -> bool:
    """Return True only when no handoff flag is set and intent is 'other' or order_id is None."""
    if rules.get("injection") or rules.get("angry") or rules.get("wants_human"):
        return False
    return rules.get("intent") == "other" or rules.get("order_id") is None


def _order_id_in_text(candidate: object, normalized_user_text: str) -> str | None:
    """Return canonical order_id only if it literally matches an ID in normalized user text."""
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    canonical = canonical_order_id(candidate)
    if not re.fullmatch(r"BL-\d{5}", canonical):
        return None
    text_ids = {canonical_order_id(f"BL-{m.group(1)}") for m in _ORDER_ID_RE.finditer(normalized_user_text)}
    return canonical if canonical in text_ids else None


def _amount_in_text(candidate: object, normalized_user_text: str) -> float | None:
    """Return rounded float amount only if that exact number appears outside order IDs."""
    if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
        return None
    num = float(candidate)
    if not math.isfinite(num) or num < 0:
        return None
    target = round(num, 2)

    masked = _ORDER_ID_RE.sub(" ", normalized_user_text)
    for match in _NUMBER_TOKEN_RE.finditer(masked):
        try:
            literal = float(match.group(0).replace(",", ""))
        except ValueError:
            continue
        if math.isfinite(literal) and abs(round(literal, 2) - target) < 0.005:
            return target
    return None


def merge(
    rules: dict[str, Any],
    llm_result: dict[str, Any] | None,
    user_text: str,
) -> dict[str, Any]:
    """Merge optional LLM field extractions onto the deterministic rules baseline."""
    merged = {
        "intent": rules.get("intent", "other"),
        "order_id": rules.get("order_id"),
        "amount": rules.get("amount"),
        "angry": bool(rules.get("angry", False)),
        "wants_human": bool(rules.get("wants_human", False)),
        "injection": bool(rules.get("injection", False)),
        "asked_for_id_before": bool(rules.get("asked_for_id_before", False)),
    }
    if merged["injection"] or not isinstance(llm_result, dict):
        return merged

    rules_intent = merged["intent"]
    llm_intent = llm_result.get("intent")
    intent_conflict = (
        (rules_intent == "refund" and llm_intent == "track")
        or (rules_intent == "track" and llm_intent == "refund")
    )

    if rules_intent == "other" and llm_intent in _VALID_FILL_INTENTS:
        merged["intent"] = llm_intent

    if llm_result.get("angry") is True:
        merged["angry"] = True
    if llm_result.get("wants_human") is True:
        merged["wants_human"] = True
    if merged["wants_human"]:
        merged["intent"] = "human"

    if not intent_conflict:
        norm_text, _ = _normalize(user_text if isinstance(user_text, str) else "")
        if merged["order_id"] is None:
            verified_id = _order_id_in_text(llm_result.get("order_id"), norm_text)
            if verified_id is not None:
                merged["order_id"] = verified_id
        if merged["amount"] is None:
            verified_amount = _amount_in_text(llm_result.get("amount"), norm_text)
            if verified_amount is not None:
                merged["amount"] = verified_amount

    return merged
