import json

import pytest

from aicat import core

CATS = [
    core.CategoryOption("1", "Mercado", "Dia a dia"),
    core.CategoryOption("2", "Outros", "Dia a dia"),
    core.CategoryOption("3", "Outros", "Receitas"),
    core.CategoryOption("4", "Transferências", None, True),
]


def answer(*items):
    return json.dumps({"items": [dict(zip(("n", "category", "confidence", "reason"), i)) for i in items]})


def test_prompt_lists_categories_examples_and_rows():
    prompt = core.build_user_prompt(
        CATS, [core.Example("PADARIA", "debit", "Dia a dia > Mercado")],
        [core.TxLine("a", "2026-12-01", "UBER  *TRIP\n123", "23.90", "BRL", "debit", "Transport")],
    )
    assert "- Dia a dia > Mercado" in prompt and "- Transferências (transfer)" in prompt
    assert "- PADARIA | debit => Dia a dia > Mercado" in prompt
    assert "1 | 2026-12-01 | debit | 23.90 BRL | UBER *TRIP 123 | Transport" in prompt


def test_answer_is_matched_by_number_and_name():
    got = core.parse_answer(
        answer((2, "dia a dia > mercado", 0.9, "padaria"), (1, "Transferencias", 2, "pix")), ["a", "b"], CATS
    )
    assert [(s.transaction_id, s.category_id, s.confidence) for s in got] == [("a", "4", 1.0), ("b", "1", 0.9)]


def test_a_category_is_never_made_up():
    got = core.parse_answer(
        answer((1, "Lazer", 0.99, "x"), (2, "Outros", 0.9, "two categories share the name"), (7, "Mercado", 1, "no row 7")),
        ["a", "b", "c"], CATS,
    )
    assert [s.category_id for s in got] == [None, None, None]
    assert all(s.confidence == 0 and not s.confident for s in got)


def test_answer_in_a_code_fence_or_with_text_around():
    body = answer((1, "Mercado", 0.8, "ok"))
    for text in (f"```json\n{body}\n```", f"Here it is: {body} Done."):
        assert core.parse_answer(text, ["a"], CATS)[0].category_id == "1"


@pytest.mark.parametrize("text", ["sorry, I can't", "[1, 2]", '{"rows": []}', "{broken"])
def test_an_answer_that_cannot_be_read_raises(text):
    with pytest.raises(ValueError):
        core.parse_answer(text, ["a"], CATS)


def test_examples_are_one_per_description_shape():
    rows = [("PIX 123 JOAO", "debit", "A"), ("PIX 456 JOAO", "debit", "B"), ("PIX 456 JOAO", "credit", "C"), ("", "debit", "D")]
    assert [e.category_label for e in core.pick_examples(rows)] == ["A", "C"]


def test_flag_note_says_what_happened():
    sure = core.Suggestion("a", "1", "Dia a dia > Mercado", 0.92, "padaria")
    weak = core.Suggestion("a", "1", "Dia a dia > Mercado", 0.4, "talvez")
    none = core.Suggestion("a", None, None, 0.0, "")
    assert core.flag_note("ia", sure) == "[ia 92%] padaria"
    assert core.flag_note("ia", weak) == "[ia 40%] talvez"
    new = core.Suggestion("a", None, None, 0.0, "juros", new_category="Renda > Rendimentos")
    assert core.flag_note("ia", new) == '[ia +] "Renda > Rendimentos": juros'
    assert core.flag_note("ia", none) == "[ia ?]"
    assert len(core.flag_note("ia", core.Suggestion("a", "1", "x", 0.9, "r" * 900))) <= 500


def test_a_category_is_found_however_the_model_wrote_it():
    cats = [core.CategoryOption("1", "Salário & Renda", "Renda"), core.CategoryOption("2", "Mercado", "Dia a dia"),
            core.CategoryOption("3", "Mercadorias", "Negócio")]
    def named(name):
        answer = json.dumps({"items": [{"n": 1, "category": name, "new_category": None, "confidence": 0.9, "reason": "x"}]})
        return core.parse_answer(answer, ["a"], cats)[0]
    for name in ["Renda > Salário & Renda", "Salário e Renda", "Renda > Salário &amp; Renda", "Renda: Salário & Renda",
                 "Renda / Salário & Renda", "- Renda > Salário & Renda", "Renda>Salário & Renda", "Salario & Renda.",
                 "Renda > Salário & Renda (transfer)", "Renda - Salário & Renda"]:
        assert named(name).category_id == "1", name
    assert named("Mercado").category_id == "2" and named("Mercadorias").category_id == "3"
    lost = named("Lazer")
    assert lost.category_id is None and lost.new_category == "Lazer"
