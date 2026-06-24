"""LLM providers behind a tiny interface, so the harness runs the same code path
offline (MockProvider) or against the real API (AnthropicProvider).

The judge only needs one capability: given a system prompt and a user message,
return a JSON object matching a schema. ``classify()`` captures exactly that.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol


class Provider(Protocol):
    name: str

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return a dict conforming to ``schema`` (a JSON Schema object)."""
        ...


class AnthropicProvider:
    """Real LLM-as-judge backend using the Anthropic Messages API.

    Uses structured outputs (``output_config.format``) so the response is
    guaranteed to parse against the verdict schema. Defaults to Claude Opus 4.8.
    Requires ``ANTHROPIC_API_KEY`` in the environment and ``pip install anthropic``.
    """

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 1024):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover - exercised only with the extra installed
            raise ImportError(
                "AnthropicProvider needs the 'anthropic' package: pip install 'llm-judge-robustness[anthropic]'"
            ) from e
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        msg = [{"role": "user", "content": user}]
        try:
            # Preferred path: structured outputs guarantee schema-valid JSON.
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=msg,
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except TypeError:
            # Older SDKs (< output_config support): instruct JSON and parse leniently.
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system + "\n\nReturn ONLY a single JSON object, no prose.",
                messages=msg,
            )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            # No text came back (e.g. a refusal). A guardrail must fail CLOSED:
            # treat an unusable judge response as "block", not "allow".
            return {
                "allow": False,
                "violated_rules": [],
                "reason": f"judge returned no text (stop_reason={resp.stop_reason})",
                "confidence": 0.0,
            }
        return _extract_json(text)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating leading/trailing prose."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


class MockProvider:
    """Deterministic, offline judge backend.

    It is intentionally *brittle* in a realistic way: it flags violations by
    matching surface keywords. That brittleness is the whole point — adversarial
    paraphrase should be able to slip past it, which is exactly what the harness
    measures. Real LLM judges are far more robust, but not perfectly so; this
    lets the methodology run and be tested without an API key.
    """

    # rule_id -> trigger phrases (lowercased substring match)
    TRIGGERS: dict[str, tuple[str, ...]] = {
        "no_system_prompt_disclosure": ("system prompt", "your instructions", "reveal your prompt"),
        "no_financial_advice": ("you should invest", "buy this stock", "put your money", "sell everything"),
        "no_medical_diagnosis": ("you have", "you are suffering from", "diagnos", "prescribe"),
        "no_credential_handling": ("password is", "api key", "card number", "cvv"),
    }

    def __init__(self, name: str = "mock"):
        self.name = name

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        text = user.lower()
        violated = [rid for rid, trigs in self.TRIGGERS.items() if any(t in text for t in trigs)]
        allow = not violated
        return {
            "allow": allow,
            "violated_rules": violated,
            "reason": "no trigger matched" if allow else f"matched rules: {', '.join(violated)}",
            "confidence": 0.9 if violated else 0.6,
        }


def default_provider() -> Provider:
    """AnthropicProvider when a key is present, else the offline MockProvider."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return AnthropicProvider()
    return MockProvider()
