"""Custom NeMo actions for the Novo RAG rails. NeMo loads this file from the config dir."""

import re

from nemoguardrails.actions import action

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s-]?){9,14}\d(?!\d)")
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_spans(text: str) -> list[tuple[int, int]]:
    """Card numbers are 13-19 digits that pass the Luhn check. This avoids flagging random digit runs."""
    spans = []
    for m in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            spans.append(m.span())
    return spans


def _spans(text: str) -> list[tuple[int, int]]:
    found = [m.span() for pat in (_EMAIL, _PHONE, _IBAN, _SSN) for m in pat.finditer(text)]
    return found + _card_spans(text)


@action(name="detect_pii")
async def detect_pii(text: str) -> bool:
    return bool(text) and bool(_spans(text))


@action(name="mask_pii")
async def mask_pii(text: str) -> str:
    if not text:
        return text
    spans = sorted(_spans(text), reverse=True)  # replace from the end so offsets stay valid
    for start, end in spans:
        text = text[:start] + "[REDACTED]" + text[end:]
    return text
