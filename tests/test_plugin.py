import datetime as dt

import pytest

from aicat import plugin as plugin_module
from aicat.plugin import NeedsAuth, PluginError
from conftest import FOOD, TRANSPORT, context, tx

MERCADO, TRANSPORTE = "Dia a dia > Mercado", "Dia a dia > Transporte"


def run(plugin, ctx=None, state=None):
    return plugin.routine({"routine": "categorize", "state": state or {}, "last_run_at": None}, ctx or context())["state"]


def test_a_confident_answer_is_applied_flagged_and_tagged(plugin, world):
    world.securo.add(tx("a", "PADARIA REAL"), tx("b", "UBER TRIP"), tx("old", "FEIRA", category=FOOD))
    world.llm.rule("PADARIA", MERCADO, 0.92).rule("UBER", "transporte", 0.8)
    state = run(plugin)
    a, b = world.securo.rows["a"], world.securo.rows["b"]
    assert (a["category_id"], a["is_flagged"], a["flag_note"], a["notes"]) == (FOOD, True, "[ai 92%] viu PADARIA REAL", "#ai")
    assert (b["category_id"], b["notes"]) == (TRANSPORT, "#ai")
    assert state["last"] == {"at": "2026-12-03", "sent": 2, "categorized": 2, "unsure": 0, "cost_usd": 0.001}
    assert state["sent_today"] == 2 and state["levels"] == {"openai/gpt-small": 0}
    # What the model was shown: categories with their groups, hidden ones left out, the person's own example.
    prompt = world.llm.requests[0]["messages"][1]["content"]
    assert "- Dia a dia > Mercado" in prompt and "- Transferências (transfer)" in prompt and "Antiga" not in prompt
    assert "- FEIRA | debit => Dia a dia > Mercado" in prompt


def test_nothing_is_sent_twice(plugin, world):
    world.securo.add(tx("a", "PADARIA"), tx("b", "COISA ESTRANHA"))
    world.llm.rule("PADARIA", MERCADO)
    state = run(plugin)
    assert world.securo.rows["b"]["category_id"] is None and world.securo.rows["b"]["notes"] == "#ai"
    assert world.securo.rows["b"]["flag_note"] == "[ai ?] viu COISA ESTRANHA"
    sent = len(world.llm.requests)
    state = run(plugin, state=state)
    assert len(world.llm.requests) == sent and state["last"] == {"at": "2026-12-03", "sent": 0}
    assert world.llm.model_calls == 1  # the model's name is checked once, then remembered


def test_rows_that_are_not_the_models_to_decide_are_left_alone(plugin, world):
    world.securo.add(
        tx("split", "MERCADO X", has_category_lines=True), tx("leg", "MERCADO X", transfer_pair_id="p1"),
        tx("shared", "MERCADO X", is_shared=True), tx("mortgage", "MERCADO X", source="mortgage_principal"),
        tx("seen", "MERCADO X", notes="almoço #AI"), tx("other-tag", "MERCADO X", notes="#aidemim"),
    )
    world.llm.rule("MERCADO", MERCADO)
    run(plugin)
    assert [w[1] for w in world.securo.writes if w[0] == "patch"] == ["other-tag"]


def test_a_weak_guess_is_applied_with_its_confidence(plugin, world):
    world.securo.add(tx("a", "LOJA 123"))
    world.llm.rule("LOJA", MERCADO, 0.4)
    state = run(plugin)
    row = world.securo.rows["a"]
    assert row["category_id"] == FOOD and row["is_flagged"] and row["flag_note"] == "[ai 40%] viu LOJA 123"
    assert state["last"]["categorized"] == 1


def test_no_fitting_category_proposes_a_new_one(plugin, world):
    world.securo.add(tx("a", "REND PAGO APLIC AUT", type="credit"), tx("b", "JUROS X"))
    world.llm.new.update({"REND": "Rendimentos", "JUROS": "mercado"})
    state = run(plugin)
    a, b = world.securo.rows["a"], world.securo.rows["b"]
    assert a["category_id"] is None and a["flag_note"] == '[ai +] "Rendimentos": viu REND PAGO APLIC AUT'
    # A "new" category that exists is simply applied.
    assert b["category_id"] == FOOD
    assert state["last"]["unsure"] == 1


def test_rows_an_earlier_version_left_empty_get_one_more_look(plugin, world):
    world.securo.add(
        tx("old", "LOJA 1", notes="#ai", is_flagged=True, flag_note="[ai ?] sem ideia"),
        tx("mine", "LOJA 2", notes="#ai", is_flagged=True, flag_note="ver depois"),
        tx("cleared", "LOJA 3", notes="#ai"),
    )
    world.llm.rule("LOJA", MERCADO, 0.4)
    state = run(plugin)
    assert world.securo.rows["old"]["category_id"] == FOOD and world.securo.rows["old"]["flag_note"].startswith("[ai 40%]")
    assert world.securo.rows["mine"]["category_id"] is None and world.securo.rows["cleared"]["category_id"] is None
    assert state["probe"] and "looked_again" not in state
    state = run(plugin, state=state)
    assert state["looked_again"]
    world.securo.add(tx("old2", "LOJA 4", notes="#ai", is_flagged=True, flag_note="[ai ?] de novo"))
    run(plugin, state=state)
    assert world.securo.rows["old2"]["category_id"] is None


def test_the_persons_own_flag_note_is_kept(plugin, world):
    world.securo.add(tx("a", "PADARIA", is_flagged=True, flag_note="perguntar ao João"))
    world.llm.rule("PADARIA", MERCADO)
    run(plugin)
    assert world.securo.rows["a"]["flag_note"] == "perguntar ao João" and world.securo.rows["a"]["category_id"] == FOOD


def test_an_unreviewed_suggestion_is_not_an_example(plugin, world):
    world.securo.add(
        tx("new", "COISA"), tx("unreviewed", "LOJA A", category=FOOD, is_flagged=True, notes="#ai"),
        tx("reviewed", "LOJA B", category=FOOD, notes="#ai"),
    )
    run(plugin)
    prompt = world.llm.requests[0]["messages"][1]["content"]
    assert "LOJA B | debit" in prompt and "LOJA A" not in prompt


def test_the_second_model_gets_only_what_the_first_could_not_decide(plugin, world):
    world.securo.add(tx("a", "PADARIA"), tx("b", "LOJA 123"), tx("c", "XYZ"))
    world.llm.rule("PADARIA", MERCADO).rule("LOJA", MERCADO, 0.3).rule("LOJA", TRANSPORTE, 0.9, model="openai/gpt-big")
    state = run(plugin, context(strong_model="openai/gpt-big"))
    first, second = world.llm.requests
    assert (first["model"], first["reasoning"]) == ("openai/gpt-small", {"effort": "low"})
    assert (second["model"], second["reasoning"]) == ("openai/gpt-big", {"effort": "medium"})
    assert "LOJA 123" in second["messages"][1]["content"] and "PADARIA" not in second["messages"][1]["content"].split("Transactions to classify")[1]
    assert world.securo.rows["b"]["category_id"] == TRANSPORT and world.securo.rows["c"]["flag_note"] == "[ai ?] viu XYZ"
    assert state["last"]["sent"] == 3 and state["sent_today"] == 5  # both passes count toward the day
    assert all("#ai" in world.securo.rows[i]["notes"] for i in "abc")


def test_the_daily_limit_caps_what_is_sent(plugin, world):
    world.securo.add(*(tx(f"t{n}", f"PADARIA {n}") for n in range(10)))
    world.llm.rule("PADARIA", MERCADO)
    state = run(plugin, context(daily_limit="4"))
    assert state["sent_today"] == 4 and sum(1 for r in world.securo.rows.values() if r["category_id"]) == 4
    scheduled = {"routine": "categorize", "state": state, "last_run_at": "2020-01-01T00:00:00+00:00"}
    state = plugin.routine(scheduled, context(daily_limit="4"))["state"]
    assert state["last"] == {"at": "2026-12-03", "note": "daily limit reached"} and len(world.llm.requests) == 1
    plugin.today = lambda: "2026-12-04"
    assert run(plugin, context(daily_limit="4"), state)["sent_today"] == 4


def test_run_now_says_so_when_the_daily_limit_is_spent(plugin, world):
    """Ending quietly looked like a run that worked: the person pressed "Run now" and nothing changed."""
    world.securo.add(*(tx(f"t{n}", f"PADARIA {n}") for n in range(6)))
    world.llm.rule("PADARIA", MERCADO)
    state = run(plugin, context(daily_limit="4"))
    with pytest.raises(PluginError, match=r"daily limit reached: 4 rows already sent today.*again at 00:00 UTC; .*raise the daily limit"):
        run(plugin, context(daily_limit="4"), state)
    plugin.now = staticmethod(lambda: dt.datetime(2026, 12, 3, 19, 30, tzinfo=dt.timezone.utc))
    just_now = {"routine": "categorize", "state": state, "last_run_at": "2026-12-03T19:10:00+00:00"}
    with pytest.raises(PluginError, match=r"again at 00:00 UTC \(21:00 in the daily time's zone\)"):
        plugin.routine(just_now, context(daily_limit="4", run_at="06:00 -03:00"))
    assert len(world.llm.requests) == 1
    assert run(plugin, context(daily_limit="10"), state)["sent_today"] == 6  # a higher limit sends the rest


def test_question_mark_lists_models_instead_of_running(plugin, world):
    world.securo.add(tx("a", "PADARIA"))
    with pytest.raises(PluginError, match=r"OpenRouter models, newest first.*openai/gpt-small \(\$0.2/\$0.8\)"):
        run(plugin, context(model="?"))
    with pytest.raises(PluginError, match="has no model 'gpt-smal'.*Closest: openai/gpt-small"):
        run(plugin, context(model="gpt-smal"))
    with pytest.raises(PluginError, match="second model field"):
        run(plugin, context(strong_model="gpt-bigg"))
    with pytest.raises(PluginError, match="matching 'big'"):
        run(plugin, context(strong_model="?big"))
    assert not world.llm.requests and not world.securo.writes


def test_a_refused_key_asks_for_a_new_one(plugin, world):
    world.securo.add(tx("a", "PADARIA"))
    world.llm.status["models"] = 401
    with pytest.raises(NeedsAuth, match="HTTP 401"):
        run(plugin)
    with pytest.raises(NeedsAuth, match="fill in the OpenRouter API key"):
        ctx = context()
        ctx.secrets = {}
        run(plugin, ctx)


def test_no_credit_stops_the_run_with_the_reason(plugin, world):
    world.securo.add(*(tx(f"t{n}", f"PADARIA {n}") for n in range(200)))
    world.llm.status["completions"] = 402
    with pytest.raises(PluginError, match="out of credit"):
        run(plugin)
    assert not world.securo.writes and len(world.llm.requests) == 0


def test_when_the_model_list_is_down_the_typed_name_is_used(plugin, world):
    world.securo.add(tx("a", "PADARIA"))
    world.llm.status["models"] = 503
    world.llm.rule("PADARIA", MERCADO)
    state = run(plugin)
    assert world.securo.rows["a"]["category_id"] == FOOD and "checked" not in state


def test_an_answer_that_cannot_be_read_is_tried_twice_then_left_to_the_person(plugin, world):
    world.securo.add(tx("a", "PADARIA"), *(tx(f"t{n}", f"UBER {n}") for n in range(30)))
    world.llm.rule("UBER", TRANSPORTE)
    world.llm.garbage_models = {"openai/gpt-small"}
    with pytest.raises(PluginError, match="couldn't read the answer of openai/gpt-small"):
        run(plugin)  # nothing came back at all: an error, so Securo backs off
    assert not world.securo.writes

    # One group fails and the other answers: the run succeeds and remembers the failed rows.
    original = world.llm.__call__

    def flaky(method, url, headers, body, timeout):
        status, data = original(method, url, headers, body, timeout)
        if b"PADARIA" in (body or b"").split(b"Transactions to classify")[-1]:
            data = {"choices": [{"message": {"content": "garbage"}, "finish_reason": "stop"}]}
        return status, data

    world.llm.garbage_models = set()
    plugin.transport = lambda m, u, h, b, t: flaky(m, u, h, b, t) if "openrouter" in u else world.securo(m, u, h, b, t)
    state = run(plugin)
    bad = [i for i, r in world.securo.rows.items() if not r["notes"]]
    assert "a" in bad and state["failed"] == {i: 1 for i in bad} and state["last"]["categorized"] == 31 - len(bad)
    state = run(plugin, state=state)
    assert state["failed"] == {} and all(r["notes"] == "#ai" for r in world.securo.rows.values())
    assert world.securo.rows["a"]["flag_note"] == "[ai ?]" and world.securo.rows["a"]["category_id"] is None


def test_a_run_that_only_times_out_says_what_to_do(plugin, world):
    world.securo.add(tx("a", "PADARIA"))
    world.llm.timeout_models = {"openai/gpt-small"}
    with pytest.raises(PluginError, match="no answer in time. Use a faster model, or raise PLUGINS_CALL_TIMEOUT"):
        run(plugin)


def test_a_short_call_sends_smaller_groups_and_stops_in_time(plugin, world):
    world.securo.add(*(tx(f"t{n:03d}", f"PADARIA {n}") for n in range(200)))
    world.llm.rule("PADARIA", MERCADO)
    now = [0.0]
    plugin.clock = lambda: now[0]
    plugin.call_seconds = lambda: 60.0
    original = world.llm.__call__

    def slow(method, url, headers, body, timeout):
        if method == "POST":
            assert 5 <= timeout <= 52
            now[0] += 5  # each request "takes" 5 s on the fake clock
        return original(method, url, headers, body, timeout)

    plugin.transport = lambda m, u, h, b, t: slow(m, u, h, b, t) if "openrouter" in u else world.securo(m, u, h, b, t)
    state = run(plugin)
    sizes = {r["messages"][1]["content"].split("Transactions to classify")[1].count("PADARIA") for r in world.llm.requests}
    assert sizes == {plugin_module.CHUNK_SHORT_CALL}
    # 4 requests a wave, 20 s a wave on the fake clock: two waves fit before the write margin.
    assert len(world.llm.requests) == 8 and state["sent_today"] == 120
    assert sum(1 for r in world.securo.rows.values() if r["category_id"]) == 120


def test_bad_settings_are_named(plugin, world):
    with pytest.raises(PluginError, match="daily limit"):
        run(plugin, context(daily_limit="many"))
    with pytest.raises(PluginError, match="tag takes letters"):
        run(plugin, context(tag="minha tag"))
    with pytest.raises(PluginError, match="provider is not one this version knows"):
        run(plugin, context(integration="sync"))


def test_a_custom_tag_and_a_securo_error(plugin, world):
    world.securo.add(tx("a", "PADARIA", notes="#ai de outra coisa"))
    world.llm.rule("PADARIA", MERCADO)
    run(plugin, context(tag="#ia"))
    assert world.securo.rows["a"]["notes"].endswith("#ia") and world.securo.rows["a"]["flag_note"].startswith("[ia 95%]")
    world.securo.fail[("GET", "/categories")] = 403
    with pytest.raises(PluginError, match="Securo answered HTTP 403 on GET /categories: nope"):
        run(plugin, context(tag="ia"))


@pytest.mark.parametrize("integration,host,style,model", [
    ("openai", "api.openai.com", "openai", "openai/gpt-small"),
    ("gemini", "generativelanguage.googleapis.com", "openai", "openai/gpt-small"),
    ("anthropic", "api.anthropic.com", "anthropic", "claude-small-9"),
])
def test_each_provider_runs_end_to_end(plugin, world, integration, host, style, model):
    from conftest import FakeLLM

    world.llm = FakeLLM(host, style).rule("PADARIA", MERCADO)
    world.securo.add(tx("a", "PADARIA"))
    run(plugin, context(integration, model=model))
    assert world.securo.rows["a"]["category_id"] == FOOD and world.securo.rows["a"]["notes"] == "#ai"


def test_the_second_look_goes_on_until_every_row_was_written(plugin, world):
    world.securo.add(*[tx(f"o{i}", f"LOJA {i}", notes="#ai", is_flagged=True, flag_note="[ai ?] nada") for i in range(4)])
    world.llm.rule("LOJA", MERCADO, 0.4)
    ctx = context(daily_limit="3")
    state = run(plugin, ctx)
    assert "looked_again" not in state


def test_the_second_look_starts_small_and_stops_when_it_does_not_help(plugin, world):
    world.securo.add(*[tx(f"o{i}", f"COISA {i}", notes="#ai", is_flagged=True, flag_note="[ai ?] nada") for i in range(40)])
    world.securo.add(tx("new", "PADARIA"))
    world.llm.rule("PADARIA", MERCADO)
    state = run(plugin)
    assert state["last"]["sent"] == 25 and state["looked_again"] and "stopped" in state["last"]["note"]
    assert world.securo.rows["new"]["category_id"] is None  # the probe takes only rows seen before
    state = run(plugin, state=state)
    assert state["last"]["sent"] == 1 and world.securo.rows["new"]["category_id"] == FOOD


def test_the_second_model_respects_the_daily_limit(plugin, world):
    world.securo.add(*[tx(f"t{i}", f"LOJA {i}") for i in range(10)])
    world.llm.rule("LOJA", MERCADO, 0.4)
    state = run(plugin, context(strong_model="openai/gpt-big", daily_limit="12"))
    assert state["sent_today"] <= 12
    assert all(world.securo.rows[f"t{i}"]["category_id"] == FOOD for i in range(10))


def _at(plugin, when):
    plugin.now = staticmethod(lambda: dt.datetime.fromisoformat(when).replace(tzinfo=dt.timezone.utc))


def test_a_daily_time_holds_scheduled_runs_until_then(plugin, world):
    world.securo.add(tx("a", "PADARIA"))
    world.llm.rule("PADARIA", MERCADO)
    ctx = context(run_at="06:00 -03:00")
    call = lambda last, state=None: plugin.routine({"routine": "categorize", "state": state or {}, "last_run_at": last}, ctx)["state"]
    _at(plugin, "2026-12-03T08:30:00")  # 05:30 in -03:00
    state = call("2026-12-03T07:30:00+00:00")
    assert world.securo.rows["a"]["category_id"] is None and not world.llm.requests
    _at(plugin, "2026-12-03T09:30:00")  # 06:30
    state = call("2026-12-03T08:30:00+00:00", state)
    assert world.securo.rows["a"]["category_id"] == FOOD and state["ran_on"] == "2026-12-03"
    world.securo.add(tx("b", "PADARIA 2"))
    _at(plugin, "2026-12-03T10:30:00")  # same day: already ran
    state = call("2026-12-03T09:30:00+00:00", state)
    assert world.securo.rows["b"]["category_id"] is None
    _at(plugin, "2026-12-04T09:10:00")  # next day, after the time
    state = call("2026-12-04T08:10:00+00:00", state)
    assert world.securo.rows["b"]["category_id"] == FOOD and state["ran_on"] == "2026-12-04"


def test_run_now_and_the_first_run_ignore_the_daily_time(plugin, world):
    world.securo.add(tx("a", "PADARIA"), tx("b", "PADARIA 2"))
    world.llm.rule("PADARIA", MERCADO)
    ctx = context(run_at="23:00")
    _at(plugin, "2026-12-03T08:00:00")
    state = plugin.routine({"routine": "categorize", "state": {}, "last_run_at": None}, ctx)["state"]
    assert world.securo.rows["a"]["category_id"] == FOOD and "ran_on" not in state
    world.securo.add(tx("c", "PADARIA 3"))
    state = plugin.routine({"routine": "categorize", "state": state, "last_run_at": "2026-12-03T07:50:00+00:00"}, ctx)["state"]
    assert world.securo.rows["c"]["category_id"] == FOOD


@pytest.mark.parametrize("typed", ["6", "25:00", "06:00 Marte/Lua", "06:00 +19:00", "manhã"])
def test_a_daily_time_that_cannot_be_read_says_how_to_write_it(plugin, world, typed):
    with pytest.raises(PluginError):
        run(plugin, context(run_at=typed))


@pytest.mark.parametrize("typed", ["06:00", "6:05", "6h", "06:00 -03:00", "06:00 UTC-3", "18:30 +0530", "06:00 utc"])
def test_the_ways_a_daily_time_can_be_written(plugin, world, typed):
    run(plugin, context(run_at=typed))


def test_below_the_minimum_confidence_the_category_is_named_not_applied(plugin, world):
    world.securo.add(tx("sure", "PADARIA REAL"), tx("guess", "LOJA 123"))
    world.llm.rule("PADARIA", MERCADO, 0.92).rule("LOJA", TRANSPORTE, 0.6)
    state = run(plugin, context(min_confidence="70"))
    sure, guess = world.securo.rows["sure"], world.securo.rows["guess"]
    assert (sure["category_id"], sure["flag_note"]) == (FOOD, "[ai 92%] viu PADARIA REAL")
    assert (guess["category_id"], guess["is_flagged"], guess["notes"]) == (None, True, "#ai")
    assert guess["flag_note"] == '[ai 60%?] "Dia a dia > Transporte": viu LOJA 123'
    assert (state["last"]["categorized"], state["last"]["unsure"]) == (1, 1)
    run(plugin, context(min_confidence="70"), state)
    assert len(world.llm.requests) == 1  # the tag still says it was seen: not paid for twice


def test_the_second_model_gets_what_is_below_the_minimum_confidence(plugin, world):
    world.securo.add(tx("a", "LOJA 123"))
    world.llm.rule("LOJA", MERCADO, 0.6).rule("LOJA", TRANSPORTE, 0.9, model="openai/gpt-big")
    run(plugin, context(strong_model="openai/gpt-big", min_confidence="80%"))
    assert len(world.llm.requests) == 2 and world.securo.rows["a"]["category_id"] == TRANSPORT


def test_no_minimum_confidence_applies_every_guess_as_before(plugin, world):
    world.securo.add(tx("a", "LOJA 123"))
    world.llm.rule("LOJA", MERCADO, 0.2)
    run(plugin)
    assert world.securo.rows["a"]["category_id"] == FOOD and world.securo.rows["a"]["flag_note"].startswith("[ai 20%] ")


@pytest.mark.parametrize("typed", ["101", "0.7", "alta", "-5"])
def test_a_minimum_confidence_that_is_not_a_percentage_is_refused(plugin, world, typed):
    with pytest.raises(PluginError, match="minimum confidence must be a whole number from 0 to 100"):
        run(plugin, context(min_confidence=typed))
