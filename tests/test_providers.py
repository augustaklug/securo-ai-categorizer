import json

import pytest

from aicat import providers
from aicat.providers import FULL, PLAIN, PROVIDERS, SCHEMA_ONLY, Client, ModelHelp, ModelInfo, resolve_model
from conftest import FakeLLM


def client(key="openrouter", llm=None):
    hosts = {"openrouter": "openrouter.ai", "openai": "api.openai.com", "anthropic": "api.anthropic.com",
             "gemini": "generativelanguage.googleapis.com"}
    llm = llm or FakeLLM(hosts[key], PROVIDERS[key].style)
    return Client(PROVIDERS[key], "key", llm), llm


USER = "Categories:\n- A\n\nTransactions to classify (...):\n1 | 2026-12-01 | debit | 1.00 BRL | PADARIA | -"


def test_every_provider_is_an_integration_and_a_host_in_the_manifest():
    import pathlib
    import urllib.parse

    manifest = json.loads((pathlib.Path(__file__).parent.parent / "securo-plugin.json").read_text())
    assert {i["key"] for i in manifest["contributes"]["integrations"]} == set(PROVIDERS)
    assert {h["host"] for h in manifest["network"]} == {urllib.parse.urlsplit(p.base).netloc for p in PROVIDERS.values()}


def test_openrouter_request_asks_for_the_schema_and_low_effort():
    c, llm = client("openrouter")
    answer = c.complete("openai/gpt-small", "sys", USER, timeout=5)
    body = llm.requests[0]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning"] == {"effort": "low"} and body["provider"] == {"require_parameters": True}
    assert answer.level == FULL and answer.cost == 0.001 and json.loads(answer.text)["items"]


@pytest.mark.parametrize("key", ["openai", "gemini"])
def test_openai_style_request(key):
    c, llm = client(key)
    c.complete("m", "sys", USER, effort="medium", timeout=5)
    body = llm.requests[0]
    assert body["reasoning_effort"] == "medium" and "reasoning" not in body and "provider" not in body
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_anthropic_request_uses_the_messages_api():
    c, llm = client("anthropic")
    answer = c.complete("claude-small-9", "sys", USER, timeout=5)
    body = llm.requests[0]
    assert body["system"] == "sys" and body["max_tokens"] >= 8000
    assert body["output_config"]["effort"] == "low" and body["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in body and json.loads(answer.text)["items"]


@pytest.mark.parametrize("refused,level", [({"reasoning"}, SCHEMA_ONLY), ({"reasoning", "response_format"}, PLAIN)])
def test_a_refused_extra_is_dropped_and_the_level_reported(refused, level):
    c, llm = client("openrouter")
    llm.refuse_param = refused
    answer = c.complete("openai/gpt-small", "sys", USER, timeout=5)
    assert answer.level == level and len(llm.requests) == level + 1
    assert not refused & set(llm.requests[-1])


def test_anthropic_effort_refused_keeps_the_schema():
    c, llm = client("anthropic")
    llm.refuse_param = {"effort"}
    assert c.complete("claude-old", "sys", USER, timeout=5).level == SCHEMA_ONLY
    assert llm.requests[-1]["output_config"] == {"format": {"type": "json_schema", "schema": providers.core.RESPONSE_SCHEMA}}


@pytest.mark.parametrize("status,kind", [(401, "auth"), (403, "auth"), (402, "credits"), (429, "rate"), (500, "server")])
def test_errors_that_stepping_down_cannot_fix_are_raised_at_once(status, kind):
    c, llm = client("openrouter")
    llm.status["completions"] = status
    with pytest.raises(providers.ProviderError) as info:
        c.complete("m", "sys", USER, timeout=5)
    assert info.value.kind == kind and "refused" in str(info.value)


def test_an_answer_cut_short_is_unreadable():
    c, _ = client("openai", lambda *a: (200, {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}))
    with pytest.raises(providers.UnreadableAnswer):
        c.complete("m", "sys", USER, timeout=5)
    c, _ = client("anthropic", lambda *a: (200, {"content": [], "stop_reason": "refusal"}))
    with pytest.raises(providers.UnreadableAnswer):
        c.complete("m", "sys", USER, timeout=5)


def test_openrouter_models_carry_prices_per_million():
    c, _ = client("openrouter")
    small = next(m for m in c.models() if m.id == "openai/gpt-small")
    assert (small.price_in, small.price_out, small.structured, small.created) == (pytest.approx(0.2), pytest.approx(0.8), True, 300)


def test_gemini_model_ids_lose_their_prefix():
    c, _ = client("gemini", lambda *a: (200, {"data": [{"id": "models/gemini-9-flash"}, {"id": "gemini-9-pro"}]}))
    assert [m.id for m in c.models()] == ["gemini-9-flash", "gemini-9-pro"]


def test_anthropic_models_are_paged():
    pages = iter([
        (200, {"data": [{"id": "claude-a", "created_at": "2026-10-01T00:00:00Z"}], "has_more": True, "last_id": "claude-a"}),
        (200, {"data": [{"id": "claude-b", "created_at": "2026-01-01T00:00:00Z"}], "has_more": False}),
    ])
    urls = []

    def transport(method, url, *rest):
        urls.append(url)
        return next(pages)

    c, _ = client("anthropic", transport)
    assert [m.id for m in c.models()] == ["claude-a", "claude-b"] and "after_id=claude-a" in urls[1]


MODELS = [
    ModelInfo("openai/gpt-small", "GPT Small", 300, 0.2, 0.8, True),
    ModelInfo("openai/gpt-big", "GPT Big", 200, 2.0, 10.0, True),
    ModelInfo("anthropic/claude-small", "Claude Small", 250, 0.1, 0.5, True),
    ModelInfo("meta/llama-tiny", "Llama Tiny", 400, 0.0, 0.0, False),
]
OR = PROVIDERS["openrouter"]


def test_a_listed_model_is_used_as_the_provider_writes_it():
    assert resolve_model(OR, " OpenAI/GPT-Small ", MODELS) == "openai/gpt-small"
    assert resolve_model(OR, "openai/gpt-small:nitro", MODELS) == "openai/gpt-small:nitro"
    assert resolve_model(PROVIDERS["gemini"], "models/gemini-9", [ModelInfo("gemini-9")]) == "gemini-9"


def test_question_mark_lists_the_usual_models_newest_first_with_prices():
    with pytest.raises(ModelHelp) as info:
        resolve_model(OR, "?", MODELS)
    text = str(info.value)
    assert text.index("openai/gpt-small ($0.2/$0.8)") < text.index("anthropic/claude-small ($0.1/$0.5)") < text.index("openai/gpt-big ($2/$10)")
    assert "llama" not in text and "US$ per million" in text and len(text) <= 450


def test_question_mark_with_text_searches_every_model():
    with pytest.raises(ModelHelp, match=r"meta/llama-tiny \(\$0/\$0\)"):
        resolve_model(OR, "? llama", MODELS)
    with pytest.raises(ModelHelp, match="no OpenRouter model matches 'zzz'"):
        resolve_model(OR, "?zzz", MODELS)


def test_a_wrong_name_gets_the_closest_ones():
    with pytest.raises(ModelHelp) as info:
        resolve_model(OR, "gpt-smal", MODELS, field="second model")
    assert "Closest: openai/gpt-small" in str(info.value) and "second model field" in str(info.value)
    with pytest.raises(ModelHelp, match="Closest: openai/gpt-small, openai/gpt-big"):
        resolve_model(OR, "gpt", MODELS)


def test_a_long_list_stays_within_what_securo_keeps():
    many = [ModelInfo(f"openai/model-with-a-long-name-{n:03d}", created=n, price_in=1.0, price_out=2.0, structured=True) for n in range(300)]
    for typed in ("?", "?long", "model-with-a-long-name"):
        with pytest.raises(ModelHelp) as info:
            resolve_model(OR, typed, many)
        assert len(str(info.value)) <= 450 and "more)" in str(info.value)


def test_openai_listing_leaves_out_what_is_not_a_chat_model():
    models = [ModelInfo("gpt-9", created=2), ModelInfo("text-embedding-9", created=3), ModelInfo("gpt-9-realtime", created=4)]
    with pytest.raises(ModelHelp) as info:
        resolve_model(PROVIDERS["openai"], "?", models)
    assert "gpt-9" in str(info.value) and "embedding" not in str(info.value) and "realtime" not in str(info.value)
