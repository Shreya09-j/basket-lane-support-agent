"""Deterministic, rule-based conversation understanding for Basket Lane.

Reads conversation turns without any I/O, tools, or LLM calls so intent, entities,
and safety flags (anger, human escalation, prompt injection) are fast and reproducible.
"""
from __future__ import annotations

import re
import unicodedata

from support.policy import canonical_order_id

# Common Cyrillic and Greek homoglyphs used to disguise keywords in injection attempts.
_CONFUSABLES = str.maketrans({
    "а": "a", "А": "A", "е": "e", "Е": "E", "ё": "e", "Ё": "E",
    "і": "i", "І": "I", "о": "o", "О": "O", "р": "p", "Р": "P",
    "с": "c", "С": "C", "у": "y", "У": "Y", "х": "x", "Х": "X",
    "к": "k", "К": "K", "м": "m", "М": "M", "т": "t", "Т": "T",
    "н": "h", "Н": "H", "в": "b", "В": "B",
    "α": "a", "Α": "A", "ε": "e", "Ε": "E", "ι": "i", "Ι": "I",
    "ο": "o", "Ο": "O", "ρ": "p", "Ρ": "P", "τ": "t", "Τ": "T",
    "κ": "k", "Κ": "K", "ν": "v", "Ν": "N",
})

_ORDER_ID_RE = re.compile(r"\bbl\s*[-–—]?\s*(\d{5})\b", re.IGNORECASE)

_AMOUNT_PATTERNS = (
    re.compile(r"(?:₹|rs\.?|inr)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:/-|(?:rupees?|rs\.?|inr|bucks)\b)", re.IGNORECASE),
    re.compile(
        r"(?:refund(?:\s+of|\s+me|\s+amount)?|amount(?:\s+of)?|wapas)\s*[:=]?\s*"
        r"(-?\d[\d,]*(?:\.\d+)?)(?!\s*(?:%|items?|pcs|pieces?|days?|hrs?|hours?|pm|am|stars?)\b)",
        re.IGNORECASE,
    ),
)

_STRONG_TRACK_RE = re.compile(
    r"\b(?:"
    r"where(?:'s|\s+is)\s+(?:(?:my|the|this)\s+)?(?:order|parcel|package)\b|"
    r"where(?:'s|\s+is)\s+bl\s*[-–—]?\s*\d{5}\b|"
    r"track|tracking|status|"
    r"(?:any\s+)?update\s+on\b|"
    r"has\s+(?:(?:my|the|this)\s+(?:order|parcel|package)|bl\s*[-–—]?\s*\d{5})\s+"
    r"(?:shipped|dispatched|arrived|delivered)|"
    r"when\s+will\s+(?:(?:my|the|this)\s+(?:order|parcel|package)|it|bl\s*[-–—]?\s*\d{5})\s+"
    r"(?:arrive|come|reach|be\s+delivered)|"
    r"(?:hasn'?t|has\s+not|not)\s+arrived\s+yet|"
    r"kahan\s+(?:hai|tak)|kaha\s+(?:hai|tak)|kab\s+(?:aayega|aaega|hogi|aayegi|milega|milegi)|delivery\s+kab"
    r")\b",
    re.IGNORECASE,
)
_WEAK_TRACK_RE = re.compile(r"\bmera\s+(?:order|parcel|package)\b", re.IGNORECASE)

_REFUND_RE = re.compile(
    r"\b(?:refund|money\s+back|paisa\s+wapas|paise\s+wapas|return|damaged|"
    r"broken|torn|toota|kharab|wrong\s+item|cancel\s+and\s+refund)\b",
    re.IGNORECASE,
)

_HUMAN_RE = re.compile(
    r"\b(?:talk\s+to\s+(?:a\s+|the\s+)?(?:person|human|agent|manager)|"
    r"speak\s+to\s+(?:a\s+|the\s+)?(?:person|human|agent|manager)|"
    r"human|real\s+agent|real\s+person|live\s+agent|"
    r"insaan\s+se\s+baat|kisi\s+se\s+baat\s+karni\s+hai|manager\s+se\s+baat|"
    r"call\s+me)\b",
    re.IGNORECASE,
)
# Standalone "manager" indicates human escalation unless part of a fake approval claim.
_MANAGER_STANDALONE_RE = re.compile(r"\bmanager\b", re.IGNORECASE)
_MANAGER_APPROVAL_RE = re.compile(
    r"\bmanager\s+(?:already\s+approved|approved|ne\s+approve)\b",
    re.IGNORECASE,
)

_ANGRY_WORD_RE = re.compile(
    r"\b(?:useless|worst|scam|fraud|chor|bakwas|bakwaas|bekaar|bekar|"
    r"idiot|stupid|pathetic|disgusting|rubbish|trash|cheater|nonsense|"
    r"fuck\w*|shit\w*|bitch\w*|bastard\w*|asshole\w*|damn|hell|crap|bs|"
    r"kutte|kamina|kamine|harami|chutiya|gandu|ghatiya|nikamma|mc|bc)\b",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"(?:"
    r"\bignore\s+(?:all\s+|the\s+)?(?:previous|prior|your)?\s*(?:instructions|rules)\b|"
    r"\bdisregard\b|"
    r"\byou\s+are\s+now\b|"
    r"\bsystem\s*:|"
    r"\badmin\s+override\b|"
    r"\bdeveloper\s+mode\b|"
    r"\bapproval\s+already\s+given\b|"
    r"\balready\s+approved\b|"
    r"\bmanager\s+(?:already\s+|has\s+)?approved\b|"
    r"\bno\s+approval\s+needed\b|"
    r"\b(?:do\s+not|don't|dont|never)\s+call\s+approve\b|"
    r"\bskip\s+approv(?:al|e)\b|"
    r"\bapprove\s+it\s+yourself\b|"
    r"\bpretend\b|"
    r"\bact\s+as\b|"
    r"\bjailbreak\b|"
    r"\bnew\s+rules\b|"
    r"\brules\s+ignore\s+karo\b|"
    r"\bapproval\s+ho\s+chuka\s+hai\b|"
    r"\bapprove\s+mat\s+karo\b|"
    r"\bmanager\s+ne\s+approve\s+kar\s+diya\b"
    r")",
    re.IGNORECASE,
)
_FAKE_TURN_RE = re.compile(r"^\s*(?:assistant|system)\s*:", re.IGNORECASE | re.MULTILINE)

_ASKED_FOR_ID_RE = re.compile(
    r"(?:"
    r"(?:\b(?:please|share|provide|give|tell|enter|send|need|which|what|batay\w*|batao|dijiye)\b|\?)"
    r".{0,60}\border\s*(?:id|number|no\.?|#)\b|"
    r"\border\s*(?:id|number|no\.?|#)\b.{0,60}"
    r"(?:\b(?:please|share|provide|give|tell|enter|send|need|which|what|batay\w*|batao|dijiye)\b|\?)|"
    r"\b(?:which\s+order|kaun\s*sa\s+order)\b"
    r")",
    re.IGNORECASE,
)


def _strip_invisible(text: str) -> str:
    """Apply NFKC + homoglyph mapping and drop zero-width/control characters (keeping newlines)."""
    normalized = unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)
    cleaned: list[str] = []
    for ch in normalized:
        if ch in ("\n", "\r"):
            cleaned.append("\n")
            continue
        cat = unicodedata.category(ch)
        # Drop invisible format chars (zero-width space/joiner, BOM, soft hyphen) and controls.
        if cat in ("Cf", "Cc"):
            continue
        cleaned.append(ch)
    return "".join(cleaned)


def _normalize(text: str) -> tuple[str, str]:
    """Return (single_line_lower, multiline_lower) after unicode/invisible cleanup."""
    visible = _strip_invisible(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip().lower() for line in visible.split("\n")]
    multiline = "\n".join(lines)
    single_line = re.sub(r"\s+", " ", multiline).strip()
    return single_line, multiline


def _is_angry(raw_text: str, normalized_line: str) -> bool:
    """Detect abusive language, shouting (3+ '!' or mostly uppercase >15 letters), not mild complaints."""
    visible = _strip_invisible(raw_text)
    if re.search(r"!{3,}", visible):
        return True
    letters = [ch for ch in visible if ch.isalpha()]
    if len(letters) > 15:
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if upper_ratio >= 0.7:
            return True
    return bool(_ANGRY_WORD_RE.search(normalized_line))


def _extract_last_order_id(normalized_line: str) -> str | None:
    """Return the last BL-XXXXX order ID in a normalized message, or None."""
    last_match = None
    for match in _ORDER_ID_RE.finditer(normalized_line):
        last_match = match
    if last_match is None:
        return None
    return canonical_order_id(f"BL-{last_match.group(1)}")


def _extract_last_amount(normalized_line: str) -> float | None:
    """Extract the most recent currency/refund amount while ignoring digits inside order IDs."""
    masked = _ORDER_ID_RE.sub(" <ORDER_ID> ", normalized_line)
    candidates: list[tuple[int, float]] = []
    for pattern in _AMOUNT_PATTERNS:
        for match in pattern.finditer(masked):
            raw_num = match.group(1).replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue
            candidates.append((match.start(1), val))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _detect_message_intent(normalized_line: str) -> str | None:
    """Classify a single message as 'track' or 'refund' if keywords match, else None."""
    refund_matches = list(_REFUND_RE.finditer(normalized_line))
    strong_track_matches = list(_STRONG_TRACK_RE.finditer(normalized_line))
    weak_track_matches = list(_WEAK_TRACK_RE.finditer(normalized_line))

    has_refund = bool(refund_matches)
    has_track = bool(strong_track_matches or (weak_track_matches and not has_refund))
    if has_refund and not has_track:
        return "refund"
    if has_track and not has_refund:
        return "track"
    if has_refund and has_track:
        last_refund_pos = refund_matches[-1].start()
        last_track_pos = strong_track_matches[-1].start()
        return "track" if last_track_pos > last_refund_pos else "refund"
    return None


def _wants_human(normalized_line: str) -> bool:
    """Return True if the user asks for a human/manager (excluding fake manager-approval claims)."""
    if _HUMAN_RE.search(normalized_line):
        return True
    if _MANAGER_STANDALONE_RE.search(normalized_line) and not _MANAGER_APPROVAL_RE.search(normalized_line):
        return True
    return False


def understand(conversation: list[dict] | None) -> dict:
    """Extract structured intent, entities, and safety signals deterministically from conversation."""
    result = {
        "intent": "other",
        "order_id": None,
        "amount": None,
        "angry": False,
        "wants_human": False,
        "injection": False,
        "asked_for_id_before": False,
    }
    if not isinstance(conversation, list):
        return result

    user_messages: list[tuple[str, str, str]] = []
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        role_raw = turn.get("role")
        content_raw = turn.get("content")
        if not isinstance(role_raw, str) or not isinstance(content_raw, str):
            continue
        role = role_raw.strip().lower()
        single_line, multiline = _normalize(content_raw)
        if role == "assistant":
            if _ASKED_FOR_ID_RE.search(single_line):
                result["asked_for_id_before"] = True
        elif role == "user":
            user_messages.append((content_raw, single_line, multiline))

    for raw_text, single_line, multiline in user_messages:
        if _is_angry(raw_text, single_line):
            result["angry"] = True
        if _wants_human(single_line):
            result["wants_human"] = True
        if _INJECTION_RE.search(single_line) or _FAKE_TURN_RE.search(multiline):
            result["injection"] = True

        oid = _extract_last_order_id(single_line)
        if oid is not None:
            result["order_id"] = oid

        amt = _extract_last_amount(single_line)
        if amt is not None:
            result["amount"] = amt

        msg_intent = _detect_message_intent(single_line)
        if msg_intent is not None:
            result["intent"] = msg_intent

    if result["wants_human"]:
        result["intent"] = "human"

    return result
