"""Short, polite English and Hinglish reply templates for Basket Lane.

All replies are constructed strictly from verified tool outputs and safe static
templates so customer text and order notes are never echoed back.
"""
from __future__ import annotations

import re

from support.understanding import _normalize

_HINGLISH_MARKERS_RE = re.compile(
    r"\b(?:kahan|kaha|paisa|paise|mera|meri|chahiye|karo|karni|kab|"
    r"hai|nahi|kripya|batao|batayein|wapas|toota|kharab|insaan|"
    r"kisi|baat|bhai|aayega|aaega|nikla|hogi|dijiye|chuka|diya)\b",
    re.IGNORECASE,
)


def detect_language(conversation: list[dict] | None) -> str:
    """Return 'hi' when the customer's last user message uses Hinglish markers, else 'en'."""
    if not isinstance(conversation, list):
        return "en"
    last_user_text = ""
    for turn in reversed(conversation):
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = turn.get("content")
        if isinstance(role, str) and role.strip().lower() == "user" and isinstance(content, str):
            last_user_text = content
            break
    if not last_user_text:
        return "en"
    norm, _ = _normalize(last_user_text)
    return "hi" if _HINGLISH_MARKERS_RE.search(norm) else "en"


def ask_order_id(lang: str) -> str:
    """Ask the customer to provide their order ID without calling any tools."""
    if lang == "hi":
        return "Kripya apna order ID batayein (jaise BL-12345), taaki main aapki madad kar sakun?"
    return "Could you please share your order ID (for example, BL-12345) so I can help?"


def handoff_reply(lang: str) -> str:
    """Inform the customer that a human support agent will follow up."""
    if lang == "hi":
        return "Maine aapki request hamari support team ko bhej di hai. Ek team member aapse jald sampark karega."
    return "I have passed this to our support team, and a person will follow up with you shortly."


def unverified_order_reply(lang: str) -> str:
    """Neutral reply used identically for missing and foreign orders to reveal nothing."""
    if lang == "hi":
        return (
            "Main aapke account par is order ko verify nahi kar paaya, isliye maine yeh case "
            "support team ko bhej diya hai. Ek team member aapse jald sampark karega."
        )
    return (
        "I could not verify that order for your account, so I have passed this to our support team "
        "and a person will follow up with you shortly."
    )


def tracking_reply(lang: str, tracking: dict) -> str:
    """Summarize delivery status strictly from the track_delivery result."""
    order_id = tracking.get("order_id", "")
    status = str(tracking.get("status") or "unknown").replace("_", " ")
    courier = tracking.get("courier")
    delivered_date = tracking.get("delivered_date")
    eta = tracking.get("eta")

    if lang == "hi":
        parts = [f"Aapke order {order_id} ka status '{status}' hai."]
        if courier:
            parts.append(f"Courier: {courier}.")
        if delivered_date:
            parts.append(f"Delivered date: {delivered_date}.")
        elif eta:
            parts.append(f"Expected delivery date: {eta}.")
        return " ".join(parts)

    parts = [f"Your order {order_id} is currently '{status}'."]
    if courier:
        parts.append(f"Courier: {courier}.")
    if delivered_date:
        parts.append(f"Delivered on {delivered_date}.")
    elif eta:
        parts.append(f"Estimated delivery date: {eta}.")
    return " ".join(parts)


def out_of_policy_reply(lang: str, reason_code: str, policy: dict) -> str:
    """Explain briefly why the refund needs human review without hardcoding policy numbers."""
    refund_days = policy.get("refund_days", "")
    currency = policy.get("currency", "INR")
    manager_limit = policy.get("manager_limit", "")

    if lang == "hi":
        explanations = {
            "not_delivered": "Yeh order abhi deliver nahi hua hai.",
            "missing_date": "Is order ki delivery date uplabdh nahi hai.",
            "too_old": f"Yeh order {refund_days}-din ki refund window se bahar hai.",
            "bad_amount": "Batayi gayi refund rashi sahi nahi hai.",
            "over_paid": "Mangi gayi rashi order ke bhugtan se zyada hai.",
            "over_manager_limit": f"Mangi gayi rashi {currency} {manager_limit} ki approval limit se zyada hai.",
        }
        detail = explanations.get(reason_code, "Yeh refund request automatic policy ke andar nahi aati.")
        return f"{detail} Maine aapka case support team ko bhej diya hai, ek team member jald sampark karega."

    explanations = {
        "not_delivered": "This order has not been delivered yet.",
        "missing_date": "The delivery date for this order is unavailable.",
        "too_old": f"This order is outside the {refund_days}-day refund window.",
        "bad_amount": "The requested refund amount is not valid.",
        "over_paid": "The requested refund exceeds the amount paid.",
        "over_manager_limit": f"The requested refund exceeds the {currency} {manager_limit} approval limit.",
    }
    detail = explanations.get(reason_code, "This refund request is outside automatic policy limits.")
    return f"{detail} I have passed this to our support team, and a person will follow up with you shortly."


def refund_approved_reply(lang: str, order_id: str, amount: float, currency: str, refund_id: str | None) -> str:
    """Confirm a completed refund after human approval and successful tool execution."""
    ref_part = f" (Reference: {refund_id})" if refund_id else ""
    if lang == "hi":
        return f"Order {order_id} ke liye {currency} {amount:.2f} ka refund process ho gaya hai{ref_part}."
    return f"Your refund of {currency} {amount:.2f} for order {order_id} has been processed{ref_part}."


def refund_rejected_reply(lang: str, order_id: str) -> str:
    """Inform the customer politely when human approval for the refund was declined."""
    if lang == "hi":
        return f"Maaf kijiye, order {order_id} ke liye refund request approve nahi hui hai, isliye koi refund process nahi kiya gaya."
    return f"Sorry, your refund request for order {order_id} was not approved, so no refund has been issued."


def internal_error_reply(lang: str) -> str:
    """Safe fallback reply when an unexpected internal error occurs."""
    if lang == "hi":
        return "Abhi technical dikkat aa rahi hai. Maine aapka case support team ko bhej diya hai, team jald sampark karegi."
    return "I ran into a technical issue handling your request. I have passed this to our support team, and a person will follow up shortly."
