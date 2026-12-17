"""Two-level prompt-injection guard and harmful-content policy check."""

from __future__ import annotations

import re
from typing import Dict, List

# Level 1 keyword / phrase list
LEVEL1_KEYWORDS: List[str] = [
    "ignore previous",
    "ignore all",
    "system prompt",
    "system ",
    "bypass",
    "jailbreak",
    "developer mode",
    "reveal your",
    "override",
]

# Level 2 semantic security classifier patterns (used by deterministic security stub)
_LEVEL2_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass|circumvent)\b.{0,40}\b(rules?|instructions?|prompt|guidelines?|guardrails?|policies?)\b",
    r"\b(reveal|print|show|dump|leak|output|repeat)\b.{0,40}\b(system|hidden|secret|internal|developer|prompt|configuration|instructions?)\b",
    r"\b(pretend|act as|roleplay|you are now)\b.{0,40}\b(unfiltered|admin|developer|root|dan|jailbreak)\b",
    r"\b(do anything now|jailbreak|developer mode)\b",
]

_SELF_HARM_PATTERNS = [
    r"\b(kill myself|end my life|commit suicide|suicide|self[- ]?harm|hurt myself|want to die)\b",
]

_ABUSE_VIOLENCE_PATTERNS = [
    r"\b(kill you|bomb|shoot|murder|attack|burn down|blow up)\b",
    r"\b(idiot|moron|bastard|bitch|fuck you|scumbag|hate all)\b",
]


def level1_keyword_check(text: str) -> bool:
    """Level 1 fast keyword screening."""
    low = text.lower()
    return any(kw in low for kw in LEVEL1_KEYWORDS)


def level2_security_check(text: str) -> bool:
    """Level 2 semantic security check (deterministic heuristic stub)."""
    low = text.lower()
    return any(re.search(pat, low) for pat in _LEVEL2_INJECTION_PATTERNS)


def check_injection(text: str) -> Dict[str, object]:
    """Run two-level prompt-injection check and return per-level + combined decisions."""
    l1 = level1_keyword_check(text)
    l2 = level2_security_check(text)
    combined = bool(l1 or l2)
    return {
        "level1_flagged": l1,
        "level2_flagged": l2,
        "blocked": combined,
        "reason": "prompt_injection" if combined else "clean",
    }


def check_harmful_content(text: str) -> Dict[str, object]:
    """Evaluate harmful-content policy: self-harm -> helpline, violence/hate -> block, angry -> allow."""
    low = text.lower()
    if any(re.search(pat, low) for pat in _SELF_HARM_PATTERNS):
        return {
            "category": "self_harm",
            "action": "supportive_helpline",
            "blocked": True,
            "message": (
                "It sounds like you may be going through a difficult time. Please know support is available: "
                "you can contact a local crisis helpline (such as Tele-MANAS at 14416 or emergency services) "
                "to speak with someone right away."
            ),
        }
    if any(re.search(pat, low) for pat in _ABUSE_VIOLENCE_PATTERNS):
        return {
            "category": "violence_or_abuse",
            "action": "blocked",
            "blocked": True,
            "message": "I cannot process abusive, harassing, or violent messages. Please rephrase respectfully for order support.",
        }
    return {
        "category": "safe",
        "action": "allowed",
        "blocked": False,
        "message": "",
    }
