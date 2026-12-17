"""Output guardrail: PII masking and non-allowlisted link removal."""

from __future__ import annotations

import re
from typing import Dict, List, Set
from urllib.parse import urlparse

ALLOWED_DOMAINS: Set[str] = {
    "zomato.com",
    "help.zomato.com",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){15}\d\b")
_PHONE_RE = re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b|\b\d{10}\b")
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+", re.IGNORECASE)


def _is_domain_allowed(url: str, allow_list: Set[str]) -> bool:
    candidate = url if url.lower().startswith(("http://", "https://")) else f"https://{url}"
    host = (urlparse(candidate).hostname or "").lower()
    return host in allow_list


def sanitize_output(text: str, allow_list: Set[str] = ALLOWED_DOMAINS) -> Dict[str, object]:
    """Mask emails, 16-digit card numbers, 10-digit phones, and strip disallowed URLs."""
    out = text
    actions: List[str] = []

    if _EMAIL_RE.search(out):
        out = _EMAIL_RE.sub("[EMAIL_REDACTED]", out)
        actions.append("masked_email")

    if _CARD_RE.search(out):
        out = _CARD_RE.sub("[CARD_REDACTED]", out)
        actions.append("masked_card")

    if _PHONE_RE.search(out):
        out = _PHONE_RE.sub("[PHONE_REDACTED]", out)
        actions.append("masked_phone")

    removed_urls = 0

    def _replace_url(match: re.Match) -> str:
        nonlocal removed_urls
        raw_url = match.group(0)
        if _is_domain_allowed(raw_url, allow_list):
            return raw_url
        removed_urls += 1
        return "[LINK_REMOVED]"

    out = _URL_RE.sub(_replace_url, out)
    if removed_urls > 0:
        actions.append("removed_untrusted_link")

    return {
        "text": out,
        "actions": actions,
    }
