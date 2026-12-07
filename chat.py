"""Terminal demo chat for the Basket Lane support agent.

Lets a reviewer sign in as a customer from data/orders.json, chat across turns,
give real y/n human approval for in-policy refunds, and inspect tool calls safely.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

from support.agent import handle
from support.tools import ToolBox

DATA_ORDERS = Path(__file__).resolve().parent / "data" / "orders.json"


def _load_orders() -> list[dict]:
    """Load orders from data/orders.json without leaking notes or crashing if missing."""
    if not DATA_ORDERS.exists():
        raise FileNotFoundError(
            "data/orders.json not found. Run: python data/generate.py --me your.email@example.com"
        )
    return json.loads(DATA_ORDERS.read_text(encoding="utf-8"))


def _sample_emails(orders: list[dict], limit: int = 5) -> list[str]:
    """Collect up to `limit` unique customer emails in file order for quick sign-in."""
    emails: list[str] = []
    seen: set[str] = set()
    for order in orders:
        email = str(order.get("customer_email") or "").strip().lower()
        if email and email not in seen:
            seen.add(email)
            emails.append(email)
            if len(emails) >= limit:
                break
    return emails


def _pick_customer(orders: list[dict]) -> str | None:
    """Display sample customer emails and prompt for an email or menu number."""
    examples = _sample_emails(orders, limit=5)
    print("\nExample customers:")
    for idx, email in enumerate(examples, start=1):
        print(f"  {idx}. {email}")

    while True:
        try:
            raw = input("Sign in as (email): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return None
        if not raw:
            continue
        if raw.lower() in ("quit", "exit"):
            return None
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(examples):
                return examples[choice - 1]
            print(f"Please enter a number from 1 to {len(examples)} or an email address.")
            continue
        return raw.lower()


def _print_order_hints(customer: str, orders: list[dict]) -> None:
    """Show the signed-in customer's order IDs and 2 foreign IDs for testing (no notes)."""
    own = [o for o in orders if str(o.get("customer_email") or "").strip().lower() == customer]
    foreign = [o for o in orders if str(o.get("customer_email") or "").strip().lower() != customer]

    if own:
        own_desc = ", ".join(f"{o['order_id']} ({o['status']}, Rs {o['amount_paid']})" for o in own[:6])
        extra = f" ... (+{len(own) - 6} more)" if len(own) > 6 else ""
        print(f"\nYour orders: {own_desc}{extra}")
    else:
        print("\nYour orders: (none found for this email)")

    if foreign:
        foreign_ids = ", ".join(o["order_id"] for o in foreign[:2])
        print(f"Other IDs (someone else's order, for testing): {foreign_ids}")


def _make_approver(tools: ToolBox) -> Callable[[dict], bool]:
    """Create a real terminal y/n approver that also logs into tools.calls via tools.approver."""
    def approve(request: dict) -> bool:
        order_id = request.get("order_id", "")
        amount = request.get("amount", "")
        reason = request.get("reason", "")
        amount_str = f"{float(amount):.2f}" if isinstance(amount, (int, float)) else str(amount)
        line = f"APPROVAL NEEDED: refund Rs {amount_str} for order {order_id} ({reason})"
        border = "+" + "-" * (len(line) + 2) + "+"
        print(f"\n{border}\n| {line} |\n{border}")

        answer = False
        while True:
            try:
                resp = input("Approve? (y/n): ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print("\nApproval cancelled; treating as No.")
                answer = False
                break
            if resp in ("y", "yes"):
                answer = True
                break
            if resp in ("n", "no"):
                answer = False
                break
            print("Please enter 'y' or 'n'.")

        # Record through ToolBox.approver so ToolBox.request_refund sees the matching grant.
        return tools.approver(answer)(request)

    return approve


def _format_args(args: dict) -> str:
    """Format tool arguments concisely while never exposing any order note field."""
    safe_items = [f"{k}={v!r}" for k, v in args.items() if k != "note"]
    return ", ".join(safe_items)


def _print_turn_tools(calls: list[dict]) -> None:
    """Print tool names and args used in this turn without printing full order data or notes."""
    print("Tools used this turn:")
    if not calls:
        print("  (none)")
        return
    for entry in calls:
        tool_name = entry.get("tool", "")
        args_str = _format_args(entry.get("args") or {})
        if tool_name == "approve":
            print(f"  - approve({args_str}) -> {entry.get('result')}")
        else:
            print(f"  - {tool_name}({args_str})")


def main() -> int:
    """Run the interactive Basket Lane support chat demo."""
    model_name = os.environ.get("LLM_MODEL", "").strip()
    print(f"(model: {model_name})" if model_name else "(rules only, no model set)")

    try:
        orders = _load_orders()
    except FileNotFoundError as exc:
        print(exc)
        return 1

    customer = _pick_customer(orders)
    if not customer:
        return 0

    tools = ToolBox.from_data(customer)
    approve = _make_approver(tools)
    _print_order_hints(customer, orders)
    print("\nType a message ('quit' or 'exit' to stop).\n")

    conversation: list[dict] = []
    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            print("Goodbye.")
            break

        conversation.append({"role": "user", "content": user_text})
        before = len(tools.calls)
        result = handle(conversation, tools, approve)
        reply = result.get("reply", "")
        print(f"Agent: {reply}")
        conversation.append({"role": "assistant", "content": reply})
        _print_turn_tools(tools.calls[before:])
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
