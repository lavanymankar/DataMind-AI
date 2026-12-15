"""Interchangeable AI Provider Layer with Privacy Gate and Deterministic Fallback.

Important: DataMind AI performs all statistical, anomaly, ML, root-cause, and verification
calculations locally using Python/pandas/SciPy/scikit-learn. External LLM providers are
optional narrative/reasoning enhancers and are NEVER required or sent raw data without
explicit user consent.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import httpx

from backend.core.config import Settings, get_settings
from backend.core.security import mask_secret, sanitize_error_message


class LLMProviderAdapter:
    """Unified adapter for deterministic fallback, OpenAI-compatible APIs, and Gemini API."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    def get_status(
        self,
        override_provider: Optional[str] = None,
        override_model: Optional[str] = None,
        override_consent: Optional[bool] = None,
    ) -> Dict[str, Any]:
        provider = (override_provider or self.settings.llm_provider or "deterministic").lower()
        consent = (
            override_consent
            if override_consent is not None
            else self.settings.allow_external_llm_data
        )
        openai_configured = bool(self.settings.openai_api_key.strip())
        gemini_configured = bool(self.settings.gemini_api_key.strip())
        local_compatible = (
            provider == "openai"
            and "localhost" in self.settings.openai_base_url or "127.0.0.1" in self.settings.openai_base_url
        )

        active_model = "datamind-deterministic-engine-v1"
        ready = True
        reason = "Built-in deterministic statistical and ML reasoning engine active."

        if provider == "openai":
            active_model = override_model or self.settings.openai_model
            if not openai_configured and not local_compatible:
                ready = False
                reason = "OPENAI_API_KEY not configured; falling back to deterministic analytical engine."
            elif not consent and not local_compatible:
                ready = False
                reason = "External AI data sharing disabled in privacy settings; falling back to deterministic engine."
            else:
                reason = f"OpenAI-compatible endpoint configured ({self.settings.openai_base_url})."
        elif provider == "gemini":
            active_model = override_model or self.settings.gemini_model
            if not gemini_configured:
                ready = False
                reason = "GEMINI_API_KEY not configured; falling back to deterministic analytical engine."
            elif not consent:
                ready = False
                reason = "External AI data sharing disabled in privacy settings; falling back to deterministic engine."
            else:
                reason = "Google Gemini API configured with user privacy consent."

        return {
            "provider": provider,
            "active_model": active_model,
            "external_llm_ready": ready and provider != "deterministic",
            "allow_external_llm_data": consent,
            "openai_key_configured": openai_configured,
            "openai_key_preview": mask_secret(self.settings.openai_api_key),
            "openai_base_url": self.settings.openai_base_url,
            "gemini_key_configured": gemini_configured,
            "gemini_key_preview": mask_secret(self.settings.gemini_api_key),
            "status_message": reason,
        }

    def synthesize_narrative(
        self,
        prompt: str,
        computed_context: Dict[str, Any],
        fallback_text: str,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        allow_external_override: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Optionally enhance computed findings using an external LLM if permitted and available.

        Never fabricates metrics: external models receive only verified aggregated summaries and
        fall back gracefully to `fallback_text` on missing keys, disabled consent, or errors.
        """
        status = self.get_status(provider_override, model_override, allow_external_override)
        provider = status["provider"]

        if provider == "deterministic" or not status["external_llm_ready"]:
            return {
                "text": fallback_text,
                "mode": "deterministic",
                "provider": "deterministic",
                "model": "datamind-deterministic-engine-v1",
                "used_external_llm": False,
                "note": status["status_message"],
            }

        system_instruction = (
            "You are DataMind AI's analytical narrator. Explain ONLY the verified metrics and "
            "statistical outputs provided in JSON. Never invent numbers, never claim causation "
            "without causal evidence, and keep language concise and executive-ready."
        )
        safe_payload = json.dumps(computed_context, default=str)[:8000]
        user_content = f"Task: {prompt}\n\nVerified Computed Context:\n{safe_payload}"

        try:
            if provider == "openai":
                text = self._call_openai(
                    system_instruction=system_instruction,
                    user_content=user_content,
                    model=status["active_model"],
                )
            elif provider == "gemini":
                text = self._call_gemini(
                    system_instruction=system_instruction,
                    user_content=user_content,
                    model=status["active_model"],
                )
            else:
                text = fallback_text

            if text and text.strip():
                return {
                    "text": text.strip(),
                    "mode": "llm_enhanced",
                    "provider": provider,
                    "model": status["active_model"],
                    "used_external_llm": True,
                    "note": "Narrative synthesized from verified analytical outputs.",
                }
        except Exception as exc:
            return {
                "text": fallback_text,
                "mode": "deterministic_fallback",
                "provider": provider,
                "model": "datamind-deterministic-engine-v1",
                "used_external_llm": False,
                "note": f"External provider unavailable ({sanitize_error_message(exc, self.settings)}); used deterministic fallback.",
            }

        return {
            "text": fallback_text,
            "mode": "deterministic",
            "provider": "deterministic",
            "model": "datamind-deterministic-engine-v1",
            "used_external_llm": False,
            "note": "Used deterministic analytical narrative.",
        }

    def _call_openai(self, system_instruction: str, user_content: str, model: str) -> str:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def _call_gemini(self, system_instruction: str, user_content: str, model: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.settings.gemini_api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"parts": [{"text": user_content}]}],
            "generationConfig": {"temperature": 0.2},
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return ""
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
