"""The model providers a connection can use, and how to talk to each.

Why a closed list. A plugin can only reach the hosts its manifest declares,
and the person installing it sees and agrees to every one of them. So "any
OpenAI-compatible URL" is not something a plugin can offer, and each provider
here is a host in the manifest. The key of a provider is also the key of an
integration in the manifest: the person picks the provider by picking the
integration, which is the one real choice list a connection form has.

Why no default model. Model names age within months and the person pays for
every call, so the model is always theirs to name. To make that workable
with a plain text field, the name is checked against the provider's own live
list: a wrong name fails with the closest names, and `?` (or `?text`) lists
what the key can use, newest first, with prices where the provider tells.

Three request shapes cover the four providers: OpenAI's chat completions
(OpenAI itself, OpenRouter and Gemini's OpenAI-compatible endpoint) and
Anthropic's Messages API.
"""
from __future__ import annotations

import datetime as dt
import difflib
from dataclasses import dataclass
from typing import Any, Optional

from aicat import core
from aicat.http import Transport, Unreachable, send, urllib_transport

#: What a request asks for beyond the prompt, from most to least. A provider
#: or model that refuses a level (HTTP 400, 404 or 422) is tried at the next,
#: and the level that worked is remembered for that model.
FULL, SCHEMA_ONLY, PLAIN = 0, 1, 2

ANTHROPIC_VERSION = "2026-10-21"
#: Room for the answer and the model's own reasoning; a low cap would cut the JSON short.
ANTHROPIC_MAX_TOKENS = 16000


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    base: str
    style: str  # "openai" | "anthropic"
    effort: str  # how a reasoning effort is asked for: "openrouter" | "openai" | "anthropic"


PROVIDERS: dict[str, Provider] = {
    p.key: p
    for p in (
        Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "openai", "openrouter"),
        Provider("openai", "OpenAI", "https://api.openai.com/v1", "openai", "openai"),
        Provider("anthropic", "Anthropic", "https://api.anthropic.com/v1", "anthropic", "anthropic"),
        Provider("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "openai", "openai"),
    )
}

#: Authors whose models OpenRouter lists first for a bare `?`. Authors, not
#: model names: these stay true from one model generation to the next.
MAIN_AUTHORS = ("openai/", "anthropic/", "google/")
#: Ids in OpenAI's list that are not chat models; only used to tidy a listing.
NOT_CHAT = ("embedding", "tts", "whisper", "dall-e", "image", "audio", "realtime", "moderation", "transcribe", "sora")


class ProviderError(Exception):
    """The provider answered with an error. `kind` says what to do about it."""

    def __init__(self, provider: Provider, status: int, detail: str):
        self.status = status
        self.detail = core.one_line(detail, 200)
        super().__init__(f"{provider.label} answered HTTP {status}" + (f": {self.detail}" if self.detail else ""))

    @property
    def kind(self) -> str:
        if self.status in (401, 403):
            return "auth"
        if self.status == 402:
            return "credits"
        if self.status == 429:
            return "rate"
        if self.status in (400, 404, 422):
            return "request"
        return "server"


class UnreadableAnswer(Exception):
    """The model answered, but not with something to parse (cut short, refused, empty)."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str = ""
    created: Optional[int] = None
    price_in: Optional[float] = None  # US$ per million tokens
    price_out: Optional[float] = None
    structured: Optional[bool] = None


@dataclass(frozen=True)
class Answer:
    text: str
    level: int
    cost: Optional[float] = None  # US$, when the provider reports it


def _error_detail(data: Any) -> str:
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("type") or "")
        if isinstance(error, str):
            return error
        return str(data.get("message") or "")
    return ""


def _epoch(value: Any) -> Optional[int]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            return int(dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
        except ValueError:
            return None
    return None


def _per_million(value: Any) -> Optional[float]:
    try:
        return float(value) * 1_000_000
    except (TypeError, ValueError):
        return None


class Client:
    def __init__(self, provider: Provider, api_key: str, transport: Transport = urllib_transport):
        self.provider = provider
        self._key = api_key
        self._transport = transport

    # -- plumbing ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        if self.provider.style == "anthropic":
            return {"x-api-key": self._key, "anthropic-version": ANTHROPIC_VERSION}
        headers = {"Authorization": f"Bearer {self._key}"}
        if self.provider.key == "openrouter":
            # How OpenRouter names the app in the person's own usage page.
            headers["X-Title"] = "Securo AI categorizer"
        return headers

    def _call(self, method: str, path: str, payload: Any = None, *, timeout: float) -> Any:
        status, data = send(
            self._transport, method, self.provider.base + path, self._headers(), payload, timeout=timeout
        )
        if status >= 400:
            raise ProviderError(self.provider, status, _error_detail(data))
        return data

    # -- models -------------------------------------------------------------

    def models(self, *, timeout: float = 20.0) -> list[ModelInfo]:
        """Every model the key can use, as the provider lists them."""
        if self.provider.style == "anthropic":
            return self._anthropic_models(timeout)
        path = "/models?output_modalities=text" if self.provider.key == "openrouter" else "/models"
        data = self._call("GET", path, timeout=timeout)
        rows = data.get("data") if isinstance(data, dict) else None
        out: list[ModelInfo] = []
        for row in rows or []:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                continue
            model_id = row["id"]
            if self.provider.key == "gemini" and model_id.startswith("models/"):
                model_id = model_id[len("models/") :]
            pricing = row.get("pricing") if isinstance(row.get("pricing"), dict) else {}
            supported = row.get("supported_parameters")
            out.append(
                ModelInfo(
                    id=model_id,
                    name=str(row.get("name") or row.get("display_name") or ""),
                    created=_epoch(row.get("created")),
                    price_in=_per_million(pricing.get("prompt")),
                    price_out=_per_million(pricing.get("completion")),
                    structured=("structured_outputs" in supported) if isinstance(supported, list) else None,
                )
            )
        return out

    def _anthropic_models(self, timeout: float) -> list[ModelInfo]:
        out: list[ModelInfo] = []
        after = ""
        for _ in range(5):
            data = self._call("GET", f"/models?limit=1000{after}", timeout=timeout)
            rows = data.get("data") if isinstance(data, dict) else None
            for row in rows or []:
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    out.append(
                        ModelInfo(row["id"], str(row.get("display_name") or ""), _epoch(row.get("created_at")))
                    )
            if not (isinstance(data, dict) and data.get("has_more") and data.get("last_id")):
                break
            after = f"&after_id={data['last_id']}"
        return out

    # -- one request ----------------------------------------------------------

    def _body(self, model: str, system: str, user: str, level: int, effort: str) -> dict[str, Any]:
        if self.provider.style == "anthropic":
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": ANTHROPIC_MAX_TOKENS,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
            output: dict[str, Any] = {}
            if level <= SCHEMA_ONLY:
                output["format"] = {"type": "json_schema", "schema": core.RESPONSE_SCHEMA}
            if level == FULL:
                output["effort"] = effort
            if output:
                body["output_config"] = output
            return body
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if level <= SCHEMA_ONLY:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "categorization", "strict": True, "schema": core.RESPONSE_SCHEMA},
            }
            if self.provider.key == "openrouter":
                # Only endpoints that really hold the model to the schema.
                body["provider"] = {"require_parameters": True}
        if level == FULL:
            # Classifying a short description doesn't need long reasoning,
            # and reasoning is most of what a large model bills.
            if self.provider.effort == "openrouter":
                body["reasoning"] = {"effort": effort}
            else:
                body["reasoning_effort"] = effort
        return body

    def _text(self, data: Any) -> str:
        if not isinstance(data, dict):
            raise UnreadableAnswer("empty answer")
        if self.provider.style == "anthropic":
            if data.get("stop_reason") in ("refusal", "max_tokens"):
                raise UnreadableAnswer(f"the model stopped early ({data['stop_reason']})")
            blocks = data.get("content") if isinstance(data.get("content"), list) else []
            text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        else:
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                # OpenRouter reports some upstream failures inside a 200.
                raise UnreadableAnswer(_error_detail(data) or "answer without choices")
            if choices[0].get("finish_reason") in ("length", "content_filter"):
                raise UnreadableAnswer(f"the model stopped early ({choices[0]['finish_reason']})")
            message = choices[0].get("message") or {}
            text = message.get("content")
            if isinstance(text, list):  # text parts
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        if not isinstance(text, str) or not text.strip():
            raise UnreadableAnswer("answer without text")
        return text

    def complete(
        self, model: str, system: str, user: str, *, level: int = FULL, effort: str = "low", timeout: float
    ) -> Answer:
        """One request, stepping down from `level` when the provider refuses what it asks for.

        Raises ProviderError, UnreadableAnswer or Unreachable.
        """
        path = "/messages" if self.provider.style == "anthropic" else "/chat/completions"
        while True:
            try:
                data = self._call("POST", path, self._body(model, system, user, level, effort), timeout=timeout)
            except ProviderError as exc:
                if exc.kind == "request" and level < PLAIN:
                    level += 1
                    continue
                raise
            usage = data.get("usage") if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}
            cost = usage.get("cost")
            return Answer(self._text(data), level, float(cost) if isinstance(cost, (int, float)) else None)


# -- choosing a model -----------------------------------------------------------


class ModelHelp(Exception):
    """Not a model to use: the message lists the ones there are."""


def _price(value: Optional[float]) -> str:
    if value is None:
        return "?"
    return f"{value:.2f}".rstrip("0").rstrip(".") if value < 10 else f"{value:.0f}"


def _entry(model: ModelInfo) -> str:
    if model.price_in is None and model.price_out is None:
        return model.id
    return f"{model.id} (${_price(model.price_in)}/${_price(model.price_out)})"


def _listing(provider: Provider, models: list[ModelInfo], query: str) -> list[ModelInfo]:
    """The models a `?` shows: the ones matching `query`, or the usual picks, newest first."""
    words = core.fold(query).split()
    if words:
        picked = [m for m in models if all(w in core.fold(f"{m.id} {m.name}") for w in words)]
    elif provider.key == "openrouter":
        picked = [m for m in models if m.id.startswith(MAIN_AUTHORS) and m.structured is not False]
    elif provider.key == "openai":
        picked = [m for m in models if not any(mark in m.id for mark in NOT_CHAT)]
    else:
        picked = list(models)
    return sorted(picked, key=lambda m: (-(m.created or 0), m.id))


def _join(entries: list[str], room: int) -> str:
    out: list[str] = []
    for entry in entries:
        if len(", ".join(out + [entry])) > room:
            break
        out.append(entry)
    more = len(entries) - len(out)
    return ", ".join(out) + (f" (+{more} more)" if more else "")


def resolve_model(provider: Provider, typed: str, models: list[ModelInfo], *, field: str = "model") -> str:
    """The model id to send for what the person typed, or ModelHelp naming the options.

    Messages stay under the 500 characters Securo keeps of a routine's error.
    """
    typed = (typed or "").strip()
    priced = any(m.price_in is not None for m in models)
    unit = " (US$ per million tokens, in/out)" if priced else ""
    if typed.startswith("?") or not typed:
        query = typed.lstrip("?").strip()
        listing = _listing(provider, models, query)
        if not listing:
            raise ModelHelp(f"no {provider.label} model matches '{query}'. Type ? alone in the {field} field for the usual ones.")
        what = f"matching '{query}'" if query else "newest first"
        head = f"{provider.label} models, {what}{unit}: "
        tail = " Type ?text to search." if not query else ""
        raise ModelHelp(head + _join([_entry(m) for m in listing], 440 - len(head) - len(tail)) + tail)
    wanted = typed[len("models/") :] if provider.key == "gemini" and typed.startswith("models/") else typed
    by_id = {m.id.casefold(): m.id for m in models}
    if wanted.casefold() in by_id:
        return by_id[wanted.casefold()]
    # OpenRouter's routing suffixes (`:nitro`, `:floor`, `:free`...) are not always listed on their own.
    base, _, suffix = wanted.partition(":")
    if provider.key == "openrouter" and suffix and base.casefold() in by_id:
        return f"{by_id[base.casefold()]}:{suffix}"
    near = [m for m in models if core.fold(wanted) in core.fold(m.id)]
    near_ids = [m.id for m in sorted(near, key=lambda m: -(m.created or 0))]
    for close in difflib.get_close_matches(wanted.casefold(), list(by_id), n=6, cutoff=0.6):
        if by_id[close] not in near_ids:
            near_ids.append(by_id[close])
    head = f"{provider.label} has no model '{core.one_line(wanted, 60)}' for this key."
    if not near_ids:
        raise ModelHelp(f"{head} Type ? in the {field} field to list the ones it has.")
    head += " Closest: "
    tail = f". Type ? in the {field} field to list more."
    raise ModelHelp(head + _join(near_ids, 440 - len(head) - len(tail)) + tail)


__all__ = [
    "Answer", "Client", "ModelHelp", "ModelInfo", "PROVIDERS", "Provider", "ProviderError",
    "UnreadableAnswer", "Unreachable", "resolve_model", "FULL", "SCHEMA_ONLY", "PLAIN",
]
