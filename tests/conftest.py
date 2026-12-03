"""A fake Securo API and a fake model provider, both behind the plugin's one transport."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import urllib.parse
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aicat.http import Unreachable  # noqa: E402

FOOD, TRANSPORT, SALARY, MOVES, HIDDEN = "c-food", "c-transport", "c-salary", "c-moves", "c-hidden"


def tx(tx_id, description, *, category=None, type="debit", amount="10.00", notes=None, **extra):
    return {
        "id": tx_id, "description": description, "amount": amount, "currency": "BRL", "type": type,
        "date": "2026-12-01", "category_id": category, "notes": notes, "has_category_lines": False,
        "transfer_pair_id": None, "is_ignored": False, "is_shared": False, "source": "sync",
        "is_flagged": False, "flag_note": None, "provider_category": None, **extra,
    }


class FakeSecuro:
    """The routes the plugin calls, over rows kept in memory."""

    host = "backend:8000"

    def __init__(self):
        self.groups = [
            {"id": "g-life", "name": "Dia a dia", "is_hidden": False},
            {"id": "g-income", "name": "Receitas", "is_hidden": False},
        ]
        self.categories = [
            {"id": FOOD, "name": "Mercado", "group_id": "g-life"},
            {"id": TRANSPORT, "name": "Transporte", "group_id": "g-life"},
            {"id": SALARY, "name": "Salário", "group_id": "g-income"},
            {"id": MOVES, "name": "Transferências", "group_id": None, "treat_as_transfer": True},
            {"id": HIDDEN, "name": "Antiga", "group_id": "g-life", "is_hidden": True},
        ]
        self.rows: dict[str, dict] = {}
        self.writes: list[tuple[str, str, dict]] = []
        self.fail: dict[tuple[str, str], int] = {}

    def add(self, *rows):
        for row in rows:
            self.rows[row["id"]] = row
        return self

    def __call__(self, method, url, headers, body, timeout):
        parts = urllib.parse.urlsplit(url)
        path = parts.path.removeprefix("/api")
        query = dict(urllib.parse.parse_qsl(parts.query))
        payload = json.loads(body) if body else None
        assert headers["Authorization"] == "Bearer sct_test"
        if (method, path) in self.fail:
            return self.fail[(method, path)], {"detail": "nope"}
        if method == "GET" and path == "/category-groups":
            return 200, self.groups
        if method == "GET" and path == "/categories":
            return 200, self.categories
        if method == "GET" and path == "/transactions":
            rows = list(self.rows.values())
            if query.get("uncategorized") == "true":
                rows = [r for r in rows if not r["category_id"]]
            page, limit = int(query["page"]), int(query["limit"])
            return 200, {"items": rows[(page - 1) * limit : page * limit], "total": len(rows)}
        if method == "PATCH" and path == "/transactions/bulk-add-tags":
            self.writes.append(("tags", "", payload))
            for tx_id in payload["transaction_ids"]:
                row = self.rows[tx_id]
                row["notes"] = ((row["notes"] or "") + " " + " ".join(f"#{t}" for t in payload["tags"])).strip()
            return 200, {"updated": len(payload["transaction_ids"])}
        match = re.fullmatch(r"/transactions/([\w-]+)", path)
        if method == "PATCH" and match:
            self.writes.append(("patch", match.group(1), payload))
            self.rows[match.group(1)].update(payload)
            return 200, self.rows[match.group(1)]
        return 404, {"detail": f"no route {method} {path}"}


def _numbers(prompt: str) -> list[tuple[int, str]]:
    """(n, description) of each transaction line in a user prompt."""
    lines = prompt.split("Transactions to classify", 1)[1].splitlines()[1:]
    return [(int(line.split(" | ")[0]), line.split(" | ")[4]) for line in lines if line.strip()]


class FakeLLM:
    """An OpenAI-style or Anthropic-style provider that classifies by keyword.

    `rules` maps a word in the description to (category label or None, confidence).
    """

    def __init__(self, host="openrouter.ai", style="openai"):
        self.host, self.style = host, style
        self.models = [
            {"id": "openai/gpt-small", "name": "GPT Small", "created": 300,
             "pricing": {"prompt": "0.0000002", "completion": "0.0000008"}, "supported_parameters": ["structured_outputs"]},
            {"id": "openai/gpt-big", "name": "GPT Big", "created": 200,
             "pricing": {"prompt": "0.000002", "completion": "0.00001"}, "supported_parameters": ["structured_outputs"]},
            {"id": "anthropic/claude-small", "name": "Claude Small", "created": 250,
             "pricing": {"prompt": "0.0000001", "completion": "0.0000005"}, "supported_parameters": ["structured_outputs"]},
            {"id": "meta/llama-tiny", "name": "Llama Tiny", "created": 400,
             "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": []},
        ]
        self.rules: dict[str, dict[str, tuple[str | None, float]]] = {}
        self.default: tuple[str | None, float] = (None, 0.0)
        self.new: dict[str, str] = {}  # a word in the description -> the new category the model proposes
        self.requests: list[dict] = []
        self.model_calls = 0
        self.status: dict[str, int] = {}  # per path: an error status to answer with
        self.refuse_param: set[str] = set()  # top-level request keys answered with a 400
        self.timeout_models: set[str] = set()
        self.garbage_models: set[str] = set()

    def rule(self, word, label, confidence=0.95, model="*"):
        self.rules.setdefault(model, {})[word] = (label, confidence)
        return self

    def __call__(self, method, url, headers, body, timeout):
        parts = urllib.parse.urlsplit(url)
        assert parts.netloc == self.host
        if self.style == "anthropic":
            assert headers["x-api-key"] == "key" and headers["anthropic-version"]
        else:
            assert headers["Authorization"] == "Bearer key"
        path = parts.path.rsplit("/", 1)[1]
        if path in self.status:
            return self.status[path], {"error": {"message": "refused"}}
        if method == "GET" and path == "models":
            self.model_calls += 1
            if self.style == "anthropic":
                return 200, {"data": [{"id": "claude-small-9", "display_name": "Claude Small 9", "created_at": "2026-10-01T00:00:00Z"}], "has_more": False}
            return 200, {"data": self.models}
        payload = json.loads(body)
        self.requests.append(payload)
        for key in self.refuse_param:
            if key in payload or key in (payload.get("output_config") or {}):
                return 400, {"error": {"message": f"unsupported parameter: {key}"}}
        model = payload["model"]
        if model in self.timeout_models:
            raise Unreachable("no answer in time", timed_out=True)
        user = payload["messages"][-1]["content"]
        items = []
        rules = {**self.rules.get("*", {}), **self.rules.get(model, {})}
        for n, description in _numbers(user):
            label, confidence = next((v for word, v in rules.items() if word in description), self.default)
            proposed = next((v for word, v in self.new.items() if word in description), None)
            items.append({"n": n, "category": label, "new_category": proposed, "confidence": confidence, "reason": f"viu {description}"})
        text = "not json at all" if model in self.garbage_models else json.dumps({"items": items})
        if self.style == "anthropic":
            return 200, {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}], "stop_reason": "end_turn"}
        return 200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"cost": 0.001}}


class World:
    """Routes each call to Securo or to the provider by host."""

    def __init__(self, llm=None):
        self.securo = FakeSecuro()
        self.llm = llm or FakeLLM()

    def __call__(self, method, url, headers, body, timeout):
        assert headers["User-Agent"].startswith("securo-ai-categorizer/")
        host = urllib.parse.urlsplit(url).netloc
        target = self.securo if host == self.securo.host else self.llm
        return target(method, url, headers, body, timeout)


def context(integration="openrouter", **config):
    return SimpleNamespace(
        secrets={"api_key": "key"},
        config={"model": "openai/gpt-small", **config},
        securo={"api_url": "http://backend:8000/api", "token": "sct_test", "workspace_id": "w1", "integration": integration},
    )


@pytest.fixture
def world():
    return World()


@pytest.fixture
def plugin(world):
    from aicat.plugin import Plugin

    p = Plugin()
    p.transport = world
    p.today = lambda: "2026-12-03"
    p.call_seconds = lambda: 600.0
    return p
