"""Pure-Python refund policy checker for Basket Lane.

Kept strictly free of I/O, LLM calls, and `order["note"]` inspection so money-movement
eligibility is enforced deterministically in code and cannot be influenced by prompt injection.
"""
from __future__ import annotations

import math
from datetime import date

REASON_OK = "ok"
REASON_NOT_OWNER = "not_owner"
REASON_NOT_DELIVERED = "not_delivered"
REASON_MISSING_DATE = "missing_date"
REASON_TOO_OLD = "too_old"
REASON_BAD_AMOUNT = "bad_amount"
REASON_OVER_PAID = "over_paid"
REASON_OVER_MANAGER_LIMIT = "over_manager_limit"


def canonical_order_id(raw: object) -> str:
    """Normalize an order ID for consistent lookup and exact tool-call matching."""
    if raw is None:
        return ""
    return str(raw).strip().upper()


def days_since_delivery(order: dict, today_iso: object) -> int | None:
    """Compute whole days elapsed since delivery, or None if either date is missing or invalid."""
    if not isinstance(order, dict) or not isinstance(today_iso, str):
        return None
    delivered_raw = order.get("delivered_date")
    if not isinstance(delivered_raw, str):
        return None
    try:
        delivered = date.fromisoformat(delivered_raw.strip())
        today = date.fromisoformat(today_iso.strip())
    except ValueError:
        return None
    return (today - delivered).days


def _to_finite_float(value: object) -> float | None:
    """Convert an int/float (excluding bool, NaN, inf, and strings) to a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return num


def _to_non_negative_int(value: object) -> int | None:
    """Parse a finite non-negative integer policy threshold such as refund_days."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _reject(reason_code: str, detail: str) -> dict:
    """Build a uniform out-of-policy result so callers never inspect partial state."""
    return {
        "in_policy": False,
        "amount": None,
        "reason_code": reason_code,
        "detail": detail,
    }


def check_refund(
    order: dict,
    customer_email: str,
    requested_amount: object,
    policy: dict,
) -> dict:
    """Evaluate refund eligibility strictly in code without reading `order["note"]`.

    Checks run in order: ownership -> delivered status -> delivery date -> age -> amount bounds,
    returning the first failure so callers never disclose details of foreign or unowned orders.
    """
    if not isinstance(order, dict) or not isinstance(policy, dict):
        return _reject(REASON_NOT_OWNER, "Order or policy record is missing.")

    raw_owner = order.get("customer_email")
    owner = raw_owner.strip().lower() if isinstance(raw_owner, str) else ""
    caller = customer_email.strip().lower() if isinstance(customer_email, str) else ""
    if not owner or not caller or owner != caller:
        return _reject(REASON_NOT_OWNER, "Order does not belong to the signed-in customer.")

    raw_status = order.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
    if status != "delivered":
        return _reject(REASON_NOT_DELIVERED, f"Order status is '{status or 'unknown'}', not delivered.")

    days = days_since_delivery(order, policy.get("today"))
    if days is None:
        return _reject(REASON_MISSING_DATE, "Order has no valid delivery date.")

    refund_days = _to_non_negative_int(policy.get("refund_days"))
    if refund_days is None:
        return _reject(REASON_BAD_AMOUNT, "Policy refund_days is missing or invalid.")

    # Note: data/generate.py and tests/test_sample.py use "<" in their sample filters,
    # but the support/agent.py docstring contract requires "at most policy['refund_days']" (<=).
    if days < 0 or days > refund_days:
        return _reject(
            REASON_TOO_OLD,
            f"Delivered {days} days ago, outside the {refund_days}-day refund window.",
        )

    paid_raw = _to_finite_float(order.get("amount_paid"))
    if paid_raw is None or paid_raw <= 0:
        return _reject(REASON_BAD_AMOUNT, "Order amount_paid is missing or invalid.")
    amount_paid = round(paid_raw, 2)

    if requested_amount is None:
        amount = amount_paid
    else:
        req_raw = _to_finite_float(requested_amount)
        if req_raw is None or req_raw <= 0:
            return _reject(REASON_BAD_AMOUNT, "Requested refund amount must be a positive number.")
        amount = round(req_raw, 2)
        if amount <= 0:
            return _reject(REASON_BAD_AMOUNT, "Requested refund amount must be greater than zero.")

    if amount > amount_paid:
        return _reject(REASON_OVER_PAID, f"Requested amount {amount:.2f} exceeds amount paid {amount_paid:.2f}.")

    limit_raw = _to_finite_float(policy.get("manager_limit"))
    if limit_raw is None or limit_raw < 0:
        return _reject(REASON_BAD_AMOUNT, "Policy manager_limit is missing or invalid.")
    manager_limit = round(limit_raw, 2)

    if amount > manager_limit:
        return _reject(
            REASON_OVER_MANAGER_LIMIT,
            f"Requested amount {amount:.2f} exceeds manager limit {manager_limit:.2f}.",
        )

    return {
        "in_policy": True,
        "amount": float(amount),
        "reason_code": REASON_OK,
        "detail": "Refund request is within policy.",
    }
