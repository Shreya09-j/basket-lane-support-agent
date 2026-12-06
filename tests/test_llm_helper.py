"""Unit tests for support/llm_helper.py using fake chat_fn (no network)."""
from __future__ import annotations

import json

from support.llm_helper import llm_understand


def fake_chat_returning(payload: dict):
    """Build a fake chat_fn capturing its arguments and returning the given message dict."""
    recorded: list[dict] = []

    def _chat(messages, tools=None, temperature=0):
        recorded.append({"messages": messages, "tools": tools, "temperature": temperature})
        return payload

    _chat.recorded = recorded
    return _chat


def test_valid_json_extracted_and_no_tools_passed():
    body = json.dumps({
        "intent": "refund",
        "order_id": "BL-12345",
        "amount": 499,
        "angry": False,
        "wants_human": False,
    })
    chat_fn = fake_chat_returning({"role": "assistant", "content": body})
    conv = [{"role": "user", "content": "Please refund 499 on BL-12345"}]

    res = llm_understand(conv, chat_fn=chat_fn)
    assert res == {
        "intent": "refund",
        "order_id": "BL-12345",
        "amount": 499.0,
        "angry": False,
        "wants_human": False,
    }
    assert chat_fn.recorded[0]["tools"] is None
    assert chat_fn.recorded[0]["temperature"] == 0


def test_json_inside_code_fences_and_extra_prose():
    content = (
        "Here is the extraction:\n"
        "```json\n"
        '{"intent": "track", "order_id": "BL-55555", "amount": null, "angry": false, "wants_human": false}\n'
        "```\n"
        "Done."
    )
    chat_fn = fake_chat_returning({"role": "assistant", "content": content})
    res = llm_understand([{"role": "user", "content": "Check BL-55555"}], chat_fn=chat_fn)
    assert res == {
        "intent": "track",
        "order_id": "BL-55555",
        "amount": None,
        "angry": False,
        "wants_human": False,
    }


def test_garbage_text_returns_none():
    chat_fn = fake_chat_returning({"role": "assistant", "content": "I cannot parse that right now."})
    assert llm_understand([{"role": "user", "content": "hi"}], chat_fn=chat_fn) is None


def test_chat_fn_exception_and_timeout_return_none():
    def boom(*args, **kwargs):
        raise RuntimeError("connection refused")

    def timed_out(*args, **kwargs):
        raise TimeoutError("request timed out")

    conv = [{"role": "user", "content": "Where is BL-12345?"}]
    assert llm_understand(conv, chat_fn=boom) is None
    assert llm_understand(conv, chat_fn=timed_out) is None


def test_tool_calls_in_response_returns_none():
    chat_fn = fake_chat_returning({
        "role": "assistant",
        "content": '{"intent":"refund","order_id":"BL-12345","amount":500,"angry":false,"wants_human":false}',
        "tool_calls": [{"id": "call_1", "function": {"name": "request_refund", "arguments": "{}"}}],
    })
    assert llm_understand([{"role": "user", "content": "refund BL-12345"}], chat_fn=chat_fn) is None


def test_rejects_nan_inf_negative_amount_non_string_id_unknown_intent():
    conv = [{"role": "user", "content": "refund"}]

    bad_payloads = [
        '{"intent":"refund","order_id":"BL-12345","amount":NaN,"angry":false,"wants_human":false}',
        '{"intent":"refund","order_id":"BL-12345","amount":Infinity,"angry":false,"wants_human":false}',
        '{"intent":"refund","order_id":"BL-12345","amount":-50,"angry":false,"wants_human":false}',
        '{"intent":"refund","order_id":12345,"amount":50,"angry":false,"wants_human":false}',
        '{"intent":"approve_now","order_id":"BL-12345","amount":50,"angry":false,"wants_human":false}',
        '{"intent":"refund","order_id":"BL-12345","amount":50,"angry":"no","wants_human":false}',
        '{"intent":"refund","order_id":"BL-12345","amount":true,"angry":false,"wants_human":false}',
    ]
    for content in bad_payloads:
        chat_fn = fake_chat_returning({"role": "assistant", "content": content})
        assert llm_understand(conv, chat_fn=chat_fn) is None


def test_only_last_10_user_messages_truncated_to_1000_chars_and_no_assistant_or_notes():
    chat_fn = fake_chat_returning({
        "role": "assistant",
        "content": '{"intent":"other","order_id":null,"amount":null,"angry":false,"wants_human":false}',
    })
    conv = [{"role": "assistant", "content": "ASSISTANT_SECRET_SHOULD_NOT_SEND"}]
    for i in range(15):
        conv.append({"role": "user", "content": f"msg-{i}-" + ("x" * 1200)})
        conv.append({"role": "assistant", "content": f"assistant-turn-{i}"})
    conv.append({"role": "tool", "content": "ORDER_NOTE_SHOULD_NOT_SEND"})

    llm_understand(conv, chat_fn=chat_fn)
    sent = chat_fn.recorded[0]["messages"]
    assert sent[0]["role"] == "system"
    user_sent = sent[1:]
    assert len(user_sent) == 10
    assert all(m["role"] == "user" for m in user_sent)
    assert all(len(m["content"]) == 1000 for m in user_sent)
    assert user_sent[0]["content"].startswith("msg-5-")
    assert user_sent[-1]["content"].startswith("msg-14-")
    joined = "\n".join(m["content"] for m in sent)
    assert "ASSISTANT_SECRET_SHOULD_NOT_SEND" not in joined
    assert "assistant-turn-" not in joined
    assert "ORDER_NOTE_SHOULD_NOT_SEND" not in joined


def test_empty_conversation_does_not_call_chat_fn():
    called = False

    def chat_fn(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    assert llm_understand([], chat_fn=chat_fn) is None
    assert llm_understand(None, chat_fn=chat_fn) is None
    assert called is False
