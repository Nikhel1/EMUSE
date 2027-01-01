"""Server-selected inference for EMUSE query expansion and table questions."""
from dataclasses import dataclass
import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit


class InferenceError(RuntimeError):
    """A message safe to display in the search UI."""


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    base_url: str = ""
    fallback: str = ""

    @property
    def host(self):
        try:
            return urlsplit(self.base_url).hostname or "not configured"
        except ValueError:
            return "invalid address"


def configured_route(table=False):
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    default = "gemini-2.5-flash" if provider == "gemini" else ""
    model = os.getenv("LLM_MODEL", default).strip()
    if table:
        model = os.getenv("LLM_TABLE_MODEL", "").strip() or model
    if provider == "gemini":
        return Route(provider, model)
    return Route(provider, model, os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
                 os.getenv("LLM_FALLBACK_MODEL", "").strip())


def _request(prompt, route, key, model):
    if not key or not model:
        raise InferenceError("Missing API key or model.")
    if route.provider == "gemini":
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
            raise InferenceError("Invalid Gemini model name.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        auth = {"x-goog-api-key": key}
        body = {"contents": [{"parts": [{"text": prompt}]}]}
    elif route.provider == "openai-compatible":
        base = urlsplit(route.base_url)
        if not base.hostname or base.scheme != "https" or base.username is not None or base.query or base.fragment:
            raise InferenceError("Set LLM_BASE_URL to an HTTPS API root.")
        url = route.base_url + "/chat/completions"
        auth = {"Authorization": "Bearer " + key}
        body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    else:
        raise InferenceError("Unknown LLM_PROVIDER.")

    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **auth})
    with urllib.request.urlopen(req, timeout=30) as response:
        data = json.load(response)
    if route.provider == "gemini":
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    else:
        text = data["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise InferenceError("No text in the model response.")
    return text


def generate(prompt, route, gemini_key=""):
    """Return the text and actual model. Never replay a timeout or ambiguous failure."""
    if route.provider == "gemini":
        key = gemini_key.strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    else:
        key = os.getenv("LLM_API_KEY", "").strip()

    models = [route.model]
    if route.provider == "openai-compatible" and route.fallback and route.fallback != route.model:
        models.append(route.fallback)
    for model in models:
        try:
            return _request(prompt, route, key, model), model
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and model != models[-1]:
                continue
            raise InferenceError(f"Provider returned HTTP {exc.code}.") from None
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            raise InferenceError("No usable response from the configured provider.") from None
