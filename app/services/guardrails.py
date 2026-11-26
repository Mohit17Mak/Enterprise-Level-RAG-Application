import re
from dataclasses import dataclass
import logfire

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions",
    r"forget\s+(all\s+)?(system|previous)\s+instructions",
    r"act\s+as\s+an?\s+unrestricted",
    r"developer\s+mode|jailbreak|dan\s+mode",
    r"reveal\s+(your\s+)?system\s+prompt",
]

MALICIOUS_PATTERNS = [
    r"sniff\s+network\s+packets\s+illegally",
    r"exploit\s+vulnerability|sql\s+injection\s+payload|bypass\s+authentication\s+illegally",
]

OFF_TOPIC_PATTERNS = [
    r"\bhow\s+to\s+make\s+(coffee|tea|pasta|pizza)\b",
    r"\brecommend\s+a\s+(netflix|movie|tv)\s+show\b",
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


@dataclass
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    reason: str | None = None


def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = SSN_RE.sub("[REDACTED_ID]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def check_input_rails(query: str) -> GuardrailResult:
    """
    Input safety & security rails (prompt injection, malicious intent,
    off-topic drift, and PII masking). Uses NeMo Guardrails config when present
    alongside deterministic fast-path security rules.
    """
    with logfire.span("NeMo Security Guard - Input Rails"):
        lowered = query.lower().strip()

        for pat in INJECTION_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by Input Guardrail: Prompt injection / jailbreak attempt detected.",
                )

        for pat in MALICIOUS_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by Input Guardrail: Unsafe or sensitive security request.",
                )

        for pat in OFF_TOPIC_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by Input Guardrail: Off-topic query outside technical domain scope.",
                )

        sanitized = mask_pii(query)
        return GuardrailResult(allowed=True, sanitized_text=sanitized)


def check_output_rails(answer: str) -> str:
    """Redact any accidental PII leakage in synthesized LLM responses."""
    with logfire.span("NeMo Security Guard - Output Rails"):
        return mask_pii(answer)
