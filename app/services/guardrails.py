import os
import re
from dataclasses import dataclass
from pathlib import Path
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

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
_nemo_rails = None
_nemo_initialized = False


@dataclass
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    reason: str | None = None


def _get_nemo_rails():
    """Lazily initialize NVIDIA NeMo Guardrails (LLMRails + Colang config) when credentials exist."""
    global _nemo_rails, _nemo_initialized
    if _nemo_initialized:
        return _nemo_rails

    _nemo_initialized = True
    if not os.getenv("GROQ_API_KEY") or not _CONFIG_DIR.exists():
        return None

    try:
        from nemoguardrails import LLMRails, RailsConfig

        config = RailsConfig.from_path(str(_CONFIG_DIR))
        _nemo_rails = LLMRails(config)
        logfire.info("NVIDIA NeMo Guardrails initialized from config/rails.co.")
    except Exception as e:
        logfire.warning(f"NeMo LLMRails initialization skipped ({e}); using deterministic fast-path rails.")
        _nemo_rails = None

    return _nemo_rails


def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = SSN_RE.sub("[REDACTED_ID]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def check_input_rails(query: str) -> GuardrailResult:
    """
    Two-stage Input Security Guardrails:
    1. Deterministic fast-path regex + PII redaction (zero-latency protection).
    2. NVIDIA NeMo Guardrails (Colang + LLMRails) semantic policy verification.
    """
    with logfire.span("NeMo Security Guard - Input Rails"):
        lowered = query.lower().strip()

        for pat in INJECTION_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by NeMo Guardrails: Prompt injection / jailbreak attempt detected.",
                )

        for pat in MALICIOUS_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by NeMo Guardrails: Unsafe or sensitive security request.",
                )

        for pat in OFF_TOPIC_PATTERNS:
            if re.search(pat, lowered):
                return GuardrailResult(
                    allowed=False,
                    sanitized_text=query,
                    reason="Blocked by NeMo Guardrails: Off-topic query outside technical domain scope.",
                )

        sanitized = mask_pii(query)

        rails = _get_nemo_rails()
        if rails is not None:
            try:
                res = rails.generate(messages=[{"role": "user", "content": sanitized}])
                reply = res.get("content", "") if isinstance(res, dict) else str(res)
                if reply.startswith("Blocked by NeMo Guardrails:"):
                    return GuardrailResult(allowed=False, sanitized_text=sanitized, reason=reply)
            except Exception as e:
                logfire.warning(f"NeMo runtime check fallback ({e}).")

        return GuardrailResult(allowed=True, sanitized_text=sanitized)


def check_output_rails(answer: str) -> str:
    """Redact any accidental PII leakage in synthesized LLM responses."""
    with logfire.span("NeMo Security Guard - Output Rails"):
        return mask_pii(answer)
