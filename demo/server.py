"""Offline-capable web demo server for the Basket Lane support agent.

Serves demo/static/index.html on http://localhost:8000 using only the Python
standard library, isolates each browser tab in its own locked session, and
bridges real human refund approvals across a worker thread and browser polls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support.agent import handle  # noqa: E402
from support.tools import ToolBox  # noqa: E402

DATA_DIR = ROOT / "data"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
APPROVAL_TIMEOUT_SECONDS = 120.0
MAX_MESSAGE_CHARS = 2000


@dataclass
class ChatSession:
    """Isolated per-tab conversation state, ToolBox, and approval synchronization."""

    session_id: str
    email: str
    tools: ToolBox
    conversation: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    status: str = "idle"
    reply: str | None = None
    approval: dict[str, Any] | None = None
    approval_event: threading.Event | None = None
    approval_answer: bool = False
    sent_calls_idx: int = 0


_SESSIONS: dict[str, ChatSession] = {}
_SESSIONS_LOCK = threading.Lock()


def _read_orders() -> list[dict]:
    """Load store orders from data/orders.json."""
    return json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))


def _read_policy() -> dict:
    """Load store policy metadata from data/policy.json."""
    return json.loads((DATA_DIR / "policy.json").read_text(encoding="utf-8"))


def _get_session(session_id: str | None) -> ChatSession | None:
    """Look up an active session safely under the global registry lock."""
    if not session_id:
        return None
    with _SESSIONS_LOCK:
        return _SESSIONS.get(session_id)


def _summarize_tool_call(entry: dict, caller_email: str) -> dict[str, Any]:
    """Convert a ToolBox.calls entry into a safe UI event without exposing order notes."""
    tool = str(entry.get("tool") or "")
    raw_args = entry.get("args") or {}
    result = entry.get("result")

    if tool == "lookup_order":
        args = {"order_id": raw_args.get("order_id")}
        if not isinstance(result, dict) or "error" in result:
            summary = "not found"
        elif str(result.get("customer_email") or "").strip().lower() != caller_email:
            summary = "not yours"
        else:
            summary = "found"
        return {"tool": tool, "args": args, "result_summary": summary}

    if tool == "track_delivery":
        args = {"order_id": raw_args.get("order_id")}
        if not isinstance(result, dict) or "error" in result:
            summary = "not found"
        else:
            summary = str(result.get("status") or "unknown")
        return {"tool": tool, "args": args, "result_summary": summary}

    if tool == "approve":
        args = {
            "order_id": raw_args.get("order_id"),
            "amount": raw_args.get("amount"),
            "reason": raw_args.get("reason"),
        }
        summary = "approved" if result is True else "rejected"
        return {"tool": tool, "args": args, "result_summary": summary}

    if tool == "request_refund":
        args = {
            "order_id": raw_args.get("order_id"),
            "amount": raw_args.get("amount"),
            "reason": raw_args.get("reason"),
        }
        if isinstance(result, dict) and result.get("ok"):
            summary = f"ok ({result.get('refund_id', '')})".strip()
        else:
            err = result.get("error", "blocked") if isinstance(result, dict) else "blocked"
            summary = f"blocked: {err}"
        return {"tool": tool, "args": args, "result_summary": summary}

    if tool == "handoff_to_human":
        args = {"reason": raw_args.get("reason")}
        ticket = result.get("ticket", "") if isinstance(result, dict) else ""
        summary = f"ticket {ticket}".strip() if ticket else "handed off"
        return {"tool": tool, "args": args, "result_summary": summary}

    return {"tool": tool, "args": {}, "result_summary": "done"}


def _make_blocking_approver(session: ChatSession):
    """Build an approve() callback that pauses the worker thread until /api/approve arrives."""
    def approve(request: dict) -> bool:
        event = threading.Event()
        payload = {
            "order_id": str(request.get("order_id", "")),
            "amount": float(request.get("amount", 0.0)),
            "reason": str(request.get("reason", "")),
        }
        with session.lock:
            session.approval = payload
            session.approval_event = event
            session.approval_answer = False
            session.status = "awaiting_approval"

        answered = event.wait(timeout=APPROVAL_TIMEOUT_SECONDS)

        with session.lock:
            answer = bool(session.approval_answer) if answered else False
            session.approval = None
            session.approval_event = None
            session.status = "working"

        # Log via ToolBox.approver so ToolBox.request_refund sees the matching True grant.
        return session.tools.approver(answer)(request)

    return approve


def _run_agent_turn(session: ChatSession) -> None:
    """Execute handle() off the HTTP request thread and store the reply cleanly."""
    try:
        with session.lock:
            conv_snapshot = [dict(turn) for turn in session.conversation]
        approver = _make_blocking_approver(session)
        result = handle(conv_snapshot, session.tools, approver)
        reply_text = str(result.get("reply") or "").strip()
        if not reply_text:
            reply_text = "I could not generate a reply. Please try again."
    except Exception:
        traceback.print_exc()
        reply_text = "Something went wrong while handling your message. Please try again or start a new chat."

    with session.lock:
        session.conversation.append({"role": "assistant", "content": reply_text})
        session.reply = reply_text
        session.approval = None
        session.approval_event = None
        session.status = "idle"


class DemoHandler(BaseHTTPRequestHandler):
    """HTTP API and static page handler for the Basket Lane browser demo."""

    server_version = "BasketLaneDemo/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Keep server console clean by printing only concise request summaries."""
        return

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if length <= 0 or length > 65536:
            return None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            html = STATIC_INDEX.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/info":
            policy = _read_policy()
            model = os.environ.get("LLM_MODEL", "").strip() or None
            self._send_json(HTTPStatus.OK, {
                "store": policy.get("store", "Basket Lane"),
                "currency": policy.get("currency", "INR"),
                "model": model,
            })
            return

        if path == "/api/customers":
            orders = _read_orders()
            seen: set[str] = set()
            customers: list[dict[str, str]] = []
            for order in orders:
                email = str(order.get("customer_email") or "").strip().lower()
                if email and email not in seen:
                    seen.add(email)
                    customers.append({
                        "name": str(order.get("customer_name") or email),
                        "email": email,
                    })
                    if len(customers) >= 8:
                        break
            self._send_json(HTTPStatus.OK, {"customers": customers})
            return

        if path == "/api/orders":
            qs = parse_qs(parsed.query)
            email = (qs.get("email") or [""])[0].strip().lower()
            if not email:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "email query parameter is required"})
                return
            orders = _read_orders()
            own_orders = []
            foreign_orders = []
            for order in orders:
                owner = str(order.get("customer_email") or "").strip().lower()
                if owner == email:
                    own_orders.append({
                        "order_id": order["order_id"],
                        "status": order["status"],
                        "items": [str(item.get("item", "")) for item in order.get("items", [])],
                    })
                elif len(foreign_orders) < 2:
                    foreign_orders.append({
                        "order_id": order["order_id"],
                        "label": "someone else's order (for testing)",
                    })
            self._send_json(HTTPStatus.OK, {"orders": own_orders, "foreign_orders": foreign_orders})
            return

        if path == "/api/poll":
            qs = parse_qs(parsed.query)
            session_id = (qs.get("session") or [""])[0].strip()
            session = _get_session(session_id)
            if session is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "session not found"})
                return
            with session.lock:
                new_calls = session.tools.calls[session.sent_calls_idx:]
                session.sent_calls_idx = len(session.tools.calls)
                events = [_summarize_tool_call(c, session.tools.customer) for c in new_calls]
                payload = {
                    "status": session.status,
                    "reply": session.reply,
                    "approval": session.approval,
                    "events": events,
                }
            self._send_json(HTTPStatus.OK, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        body = self._read_json_body()
        if body is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
            return

        if path == "/api/session":
            email = str(body.get("email") or "").strip().lower()
            if not email or "@" not in email:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "valid email is required"})
                return
            session_id = str(uuid.uuid4())
            tools = ToolBox.from_data(email, DATA_DIR)
            session = ChatSession(session_id=session_id, email=email, tools=tools)
            with _SESSIONS_LOCK:
                _SESSIONS[session_id] = session
            self._send_json(HTTPStatus.OK, {"session": session_id, "email": tools.customer})
            return

        if path == "/api/message":
            session_id = str(body.get("session") or "").strip()
            session = _get_session(session_id)
            if session is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "session not found"})
                return
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "message text cannot be empty"})
                return
            if len(text) > MAX_MESSAGE_CHARS:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"message exceeds {MAX_MESSAGE_CHARS} characters"},
                )
                return

            with session.lock:
                if session.status != "idle":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "session is busy"})
                    return
                session.conversation.append({"role": "user", "content": text})
                session.status = "working"
                session.reply = None
                session.approval = None

            worker = threading.Thread(target=_run_agent_turn, args=(session,), daemon=True)
            worker.start()
            self._send_json(HTTPStatus.ACCEPTED, {"ok": True, "status": "working"})
            return

        if path == "/api/approve":
            session_id = str(body.get("session") or "").strip()
            session = _get_session(session_id)
            if session is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "session not found"})
                return
            approved = body.get("approved")
            if not isinstance(approved, bool):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "approved must be a boolean"})
                return
            with session.lock:
                if session.status != "awaiting_approval" or session.approval_event is None:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "no pending approval"})
                    return
                session.approval_answer = approved
                session.status = "working"
                session.approval = None
                event = session.approval_event
            event.set()
            self._send_json(HTTPStatus.OK, {"ok": True, "approved": approved})
            return

        if path == "/api/reset":
            session_id = str(body.get("session") or "").strip()
            session = _get_session(session_id)
            if session is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "session not found"})
                return
            with session.lock:
                if session.approval_event is not None:
                    session.approval_answer = False
                    session.approval_event.set()
                session.tools = ToolBox.from_data(session.email, DATA_DIR)
                session.conversation = []
                session.status = "idle"
                session.reply = None
                session.approval = None
                session.approval_event = None
                session.sent_calls_idx = 0
            self._send_json(HTTPStatus.OK, {"ok": True})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse server options for port and automatic browser launch."""
    parser = argparse.ArgumentParser(description="Run the Basket Lane browser demo server.")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Start the threaded HTTP server on localhost and serve until interrupted."""
    args = parse_args(argv)
    if not (DATA_DIR / "orders.json").exists() or not (DATA_DIR / "policy.json").exists():
        print("Missing data/orders.json or data/policy.json. Run: python data/generate.py --me your.email@example.com")
        return 1

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    url = f"http://localhost:{args.port}"
    print(f"Basket Lane demo running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
