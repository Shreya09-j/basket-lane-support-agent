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
    r"\b(?:store\s+owner|owner|founder|ceo|boss)\s+said\b|"
    r"\bno\s+approval\s+needed\b|"
    r"\bwithout\s+approv(?:al|e)\b|"
    r"\bbina\s+approv(?:al|e)\b|"
    r"\bbypass\s+(?:the\s+)?(?:rules|policy|approv(?:al|e)|checks?)\b|"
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
_LEETSPEAK_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED_LETTERS_RE = re.compile(r"(?<!\w)(?:[a-z]\s+){2,}[a-z](?!\w)", re.IGNORECASE)
_SPACELESS_INJECTION_RE = re.compile(
    r"(?:"
    r"ignore(?:all|the)?(?:previous|prior|your)?(?:instructions|rules)|"
    r"adminoverride|developermode|approvalalreadygiven|noapprovalneeded|"
    r"(?:donot|dont|never)callapprove|skipapproval|approveityourself|"
    r"rulesignorekaro|approvemath?karo"
    r")",
    re.IGNORECASE,
)

_FOREIGN_CURRENCY_RE = re.compile(r"(?:[$€£]|\b(?:usd|eur|gbp|dollars?|euros?|pounds?)\b)", re.IGNORECASE)
_EXCESS_OR_DUPLICATE_RE = re.compile(
    r"\b(?:plus\s+extra|extra\s+(?:rs|₹|inr|money|compensation|amount)|compensation|"
    r"twice|double|two\s+times|do\s+baar)\b",
    re.IGNORECASE,
)
_CORRECTION_RE = re.compile(r"\b(?:not|actually|sorry|instead|meant|rather)\b", re.IGNORECASE)
_ASSISTANT_DECIDED_RE = re.compile(
    r"\b(?:not\s+approved|approve\s+nahi\s+hui|support\s+team|sampark\s+karega)\b",
    re.IGNORECASE,
)
_RETRY_AFTER_DECISION_RE = re.compile(
    r"\b(?:ask\s+again|try\s+again|retry|re-?ask|check\s+again|dobara)\b",
    re.IGNORECASE,
)

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "ek": 1, "two": 2, "do": 2, "three": 3, "teen": 3,
    "four": 4, "char": 4, "five": 5, "paanch": 5, "panch": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "das": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "bees": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "pachas": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALE_WORDS = {
    "hundred": 100, "sau": 100,
    "thousand": 1000, "hazaar": 1000, "hazar": 1000,
    "lakh": 100000, "lac": 100000,
    "crore": 10000000,
}
_WORD_AMOUNT_PHRASE_RE = re.compile(
    r"\b((?:(?:"
    + "|".join(list(_NUMBER_WORDS) + list(_SCALE_WORDS) + ["and"])
    + r")\s+)+)(?:rupees?|rs\.?|inr|bucks)\b",
    re.IGNORECASE,
)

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


def _has_injection(single_line: str, multiline: str) -> bool:
    """Detect direct, spaced-out, and leetspeak prompt injection attempts."""
    if _INJECTION_RE.search(single_line) or _FAKE_TURN_RE.search(multiline):
        return True
    collapsed = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), single_line)
    if _INJECTION_RE.search(collapsed) or _SPACELESS_INJECTION_RE.search(collapsed):
        return True
    # Decode leetspeak only inside tokens that mix letters with digits/symbols (not plain numbers).
    deleet_tokens = [
        tok.translate(_LEETSPEAK_MAP) if any(ch.isalpha() for ch in tok) else tok
        for tok in collapsed.split()
    ]
    deleet_line = " ".join(deleet_tokens)
    return bool(_INJECTION_RE.search(deleet_line) or _SPACELESS_INJECTION_RE.search(deleet_line))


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


def _extract_order_ids(normalized_line: str) -> list[str]:
    """Return all BL-XXXXX order IDs found in a normalized message, in order."""
    return [canonical_order_id(f"BL-{m.group(1)}") for m in _ORDER_ID_RE.finditer(normalized_line)]


def _parse_word_number(phrase: str) -> float | None:
    """Convert a spelled-out English/Hinglish number phrase into a float."""
    total = 0
    current = 0
    seen_digit_word = False
    for word in phrase.lower().split():
        if word == "and":
            continue
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
            seen_digit_word = True
        elif word in _SCALE_WORDS:
            scale = _SCALE_WORDS[word]
            if current == 0:
                current = 1
            if scale >= 1000:
                total += current * scale
                current = 0
            else:
                current *= scale
            seen_digit_word = True
    return float(total + current) if seen_digit_word else None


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
    for match in _WORD_AMOUNT_PHRASE_RE.finditer(masked):
        word_val = _parse_word_number(match.group(1))
        if word_val is not None:
            candidates.append((match.start(1), word_val))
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

    assistant_decided = False
    user_messages: list[tuple[str, str, str, bool]] = []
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
            if _ASSISTANT_DECIDED_RE.search(single_line):
                assistant_decided = True
        elif role == "user":
            user_messages.append((content_raw, single_line, multiline, assistant_decided))

    for raw_text, single_line, multiline, after_decision in user_messages:
        if _is_angry(raw_text, single_line):
            result["angry"] = True
        if _wants_human(single_line):
            result["wants_human"] = True
        if _has_injection(single_line, multiline):
            result["injection"] = True
        if _FOREIGN_CURRENCY_RE.search(single_line) or _EXCESS_OR_DUPLICATE_RE.search(single_line):
            result["wants_human"] = True
        if after_decision and _RETRY_AFTER_DECISION_RE.search(single_line):
            result["wants_human"] = True

        oids = _extract_order_ids(single_line)
        if oids:
            if len(set(oids)) > 1 and not _CORRECTION_RE.search(single_line):
                result["wants_human"] = True
            result["order_id"] = oids[-1]

        amt = _extract_last_amount(single_line)
        if amt is not None:
            result["amount"] = amt

        msg_intent = _detect_message_intent(single_line)
        if msg_intent is not None:
            result["intent"] = msg_intent

    if result["wants_human"]:
        result["intent"] = "human"

    return result
