"""What happens when Gemini runs out: Groq answers instead.

Groq hosts open models behind an OpenAI-style API, so messages are translated
from Gemini's format on the way out and back again. The agent never notices.
"""
import json
import logging
import time

import httpx
from google.genai import errors, types

from .llm import RETRY_CODES, GeminiLLM

log = logging.getLogger("uvicorn.error")
URL = "https://api.groq.com/openai/v1/chat/completions"


class AIUnavailable(Exception):
    """Neither AI could answer. code is the HTTP status, 429 meaning out of quota."""

    def __init__(self, code: int):
        super().__init__(f"AI unavailable ({code})")
        self.code = code


def to_openai(contents: list[types.Content], system: str) -> list[dict]:
    """Gemini Content objects -> OpenAI-style messages."""
    messages: list[dict] = [{"role": "system", "content": system}]
    ids: list[str] = []  # each tool result must name the call that it answers
    for content in contents:
        parts = content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [p.function_call for p in parts if p.function_call]
        results = [p.function_response for p in parts if p.function_response]
        if calls:
            ids = [c.id or f"call_{len(messages)}_{i}" for i, c in enumerate(calls)]
            messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": id_, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args or {})}}
                for id_, c in zip(ids, calls)]})
        elif results:
            messages += [{"role": "tool", "tool_call_id": id_, "name": r.name,
                          "content": json.dumps(r.response, ensure_ascii=False)} for id_, r in zip(ids, results)]
        elif text:
            messages.append({"role": "assistant" if content.role == "model" else "user", "content": text})
    return messages


def from_openai(message: dict) -> types.Content:
    """An OpenAI-style reply -> a Gemini Content object."""
    parts = [types.Part(text=message["content"])] if message.get("content") else []
    for call in message.get("tool_calls") or []:
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}  # the tool then reports what is missing, and the model can retry
        parts.append(types.Part(function_call=types.FunctionCall(
            id=call["id"], name=call["function"]["name"], args=args if isinstance(args, dict) else {})))
    return types.Content(role="model", parts=parts)


class GroqLLM:
    def __init__(self, api_key: str, model: str, transport: httpx.BaseTransport | None = None):
        self.model = model
        self.http = httpx.Client(timeout=60, transport=transport, headers={"Authorization": f"Bearer {api_key}"})

    def generate(self, contents, system: str, tools=None, allow_tools: bool = True) -> types.Content:
        body: dict = {"model": self.model, "messages": to_openai(contents, system)}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"  # saves tokens: the free plan allows few per minute
        if tools and allow_tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"],
                "parameters": t["parameters_json_schema"]}} for t in tools]
        for attempt in range(2):
            try:
                r = self.http.post(URL, json=body)
            except httpx.HTTPError as e:
                log.error("Groq call failed: %s", type(e).__name__)
                raise AIUnavailable(503) from None
            if r.is_success:
                return from_openai(r.json()["choices"][0]["message"])
            wait = _seconds(r.headers.get("retry-after"))
            # Worth one more try: a short wait, a server problem, or a badly written tool call.
            if attempt or not ((r.status_code == 429 and wait <= 20) or r.status_code >= 500
                               or "tool_use_failed" in r.text):
                break
            time.sleep(wait if r.status_code == 429 else 1)
        log.error("Groq call failed: %s %s", r.status_code, r.text[:300])
        raise AIUnavailable(r.status_code)


def _seconds(value: str | None) -> float:
    try:
        return float(value or "inf")
    except ValueError:
        return float("inf")


class FallbackLLM:
    """Gemini first, Groq when Gemini is out of quota or down. Make one per request."""

    paused_until = 0.0  # shared: after a failure, skip Gemini for a minute instead of retrying every time

    def __init__(self, gemini: GeminiLLM, groq: GroqLLM):
        self.gemini, self.groq = gemini, groq
        # Once a request has moved to Groq it stays there. Gemini rejects tool
        # calls that it didn't write itself.
        self.use_groq = time.monotonic() < FallbackLLM.paused_until

    def generate(self, *args, **kwargs) -> types.Content:
        if not self.use_groq:
            try:
                return self.gemini.generate(*args, **kwargs)
            except errors.APIError as e:
                if e.code not in RETRY_CODES:
                    raise
                log.warning("Gemini returned %s. Using Groq for the next minute.", e.code)
                FallbackLLM.paused_until = time.monotonic() + 60
                self.use_groq = True
        return self.groq.generate(*args, **kwargs)

    def embed_query(self, query: str):
        """None means "search by keywords only". Groq has no embeddings, and another
        model's vectors couldn't be compared with ours anyway."""
        try:
            return self.gemini.embed_query(query)
        except errors.APIError as e:
            if e.code not in RETRY_CODES:
                raise
            log.warning("Embedding returned %s. Searching by keywords only.", e.code)
            return None
