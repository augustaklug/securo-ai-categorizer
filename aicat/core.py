"""Building the request to the model and reading its answer.

No network and nothing of Securo here, so it can be tested alone.
"""
from __future__ import annotations

import difflib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

#: Examples of the person's own categorized history sent with each request.
MAX_EXAMPLES = 150

#: Below this the answer counts as unsure: it goes to the second model when
#: there is one. The category is applied either way, flagged for review, with
#: the confidence in the note.
MIN_CONFIDENCE = 0.5


@dataclass(frozen=True)
class CategoryOption:
    id: str
    name: str
    group: Optional[str] = None
    is_transfer: bool = False

    @property
    def label(self) -> str:
        return f"{self.group} > {self.name}" if self.group else self.name


@dataclass(frozen=True)
class TxLine:
    id: str
    date: str
    description: str
    amount: str
    currency: str
    type: str  # debit | credit
    provider_category: Optional[str] = None


@dataclass(frozen=True)
class Example:
    description: str
    type: str
    category_label: str


@dataclass(frozen=True)
class Suggestion:
    transaction_id: str
    category_id: Optional[str]
    category_label: Optional[str]
    confidence: float
    reason: str
    #: A category the model would create, when none of the list fits.
    new_category: Optional[str] = None
    #: Below the confidence the person asked for: the category is only named in the note.
    held: bool = False

    @property
    def applies(self) -> bool:
        return self.category_id is not None and not self.held

    @property
    def confident(self) -> bool:
        return self.category_id is not None and self.confidence >= MIN_CONFIDENCE


def chunks(items: Sequence[Any], size: int) -> list[list[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def fold(text: str) -> str:
    """Text without accents, case or repeated spaces, to compare names."""
    plain = unicodedata.normalize("NFKD", text or "")
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", plain).strip().casefold()


def one_line(text: Optional[str], limit: int = 160) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:limit]


def pick_examples(rows: Iterable[tuple[str, str, str]], limit: int = MAX_EXAMPLES) -> list[Example]:
    """One example per description, in the order given (most recent first).

    `rows` is (description, type, category label). Descriptions that differ
    only in digits (a date, an installment, a code) count as the same.
    """
    seen: set[str] = set()
    picked: list[Example] = []
    for description, tx_type, label in rows:
        key = re.sub(r"\d+", "#", fold(description)) + "|" + tx_type
        if not description or key in seen:
            continue
        seen.add(key)
        picked.append(Example(one_line(description, 80), tx_type, label))
        if len(picked) >= limit:
            break
    return picked


SYSTEM_PROMPT = """You classify one person's bank and card transactions into the categories of their personal finance app.

Rules:
- Use only categories from the list, written exactly as they appear there.
- Answer one entry per transaction, with the same number "n".
- Always choose the category of the list that fits best, even when you are not sure: the person reviews every choice, and "confidence" says how sure you are.
- Only when no category of the list could reasonably hold the transaction, answer "category": null and put in "new_category" the name of the category you would create for it: short, in the language and style of the list, as "Group > Name" when it belongs in one of the list's groups. Otherwise "new_category" is null.
- The examples show how this person already classified similar transactions: follow the same judgment.
- A debit is money that left, a credit is money that came in. An income category doesn't fit an ordinary debit.
- A move between the person's own accounts, a card bill payment, or money put into or taken out of an investment goes to a category marked (transfer), when a fitting one exists.
- What an investment or an account paid the person (interest, yield, dividends) is income, not a transfer: it goes to an income category, never to one marked (transfer).
- "(transfer)" is a mark of the list, not part of the name: leave it out of the answer.
- "confidence" goes from 0 to 1: above 0.9 only when the merchant or the kind of entry is unmistakable, below 0.5 when it is a guess.
- "reason" is one short sentence saying what in the description led to the choice, written in the language of the category names.

Answer with JSON only, in this shape: {"items": [{"n": 1, "category": "...", "new_category": null, "confidence": 0.0, "reason": "..."}]}"""

#: The answer's shape, for providers that can hold a model to a JSON schema.
#: Kept to what every provider's strict mode takes: no numeric bounds, every
#: property required, no extra properties.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "category": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "new_category": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["n", "category", "new_category", "confidence", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def build_user_prompt(
    categories: Sequence[CategoryOption], examples: Sequence[Example], txs: Sequence[TxLine]
) -> str:
    parts = ["Categories:"]
    for cat in categories:
        parts.append(f"- {cat.label}" + (" (transfer)" if cat.is_transfer else ""))
    if examples:
        parts.append("")
        parts.append("Already classified by this person (description | type => category):")
        for ex in examples:
            parts.append(f"- {ex.description} | {ex.type} => {ex.category_label}")
    parts.append("")
    parts.append("Transactions to classify (n | date | type | amount | description | category reported by the bank):")
    for n, tx in enumerate(txs, start=1):
        parts.append(
            " | ".join(
                [
                    str(n),
                    tx.date,
                    tx.type,
                    f"{tx.amount} {tx.currency}",
                    one_line(tx.description) or "-",
                    one_line(tx.provider_category, 60) or "-",
                ]
            )
        )
    return "\n".join(parts)


def _key(text: str) -> str:
    """A name reduced to its letters and digits, so punctuation and spacing don't matter."""
    return re.sub(r"[\W_]+", "", fold(html.unescape(text or "")))


class _Categories:
    """Finds the category a model named, however it wrote the name.

    Models copy the list loosely: another separator after the group, "e" for
    "&", an HTML entity, the "(transfer)" mark, a bullet, a final dot. The
    full label decides first, then the bare name, then the closest of either;
    a name two categories share, or one close to two, resolves to none.
    """

    def __init__(self, categories: Sequence[CategoryOption]):
        self._index: dict[str, Optional[CategoryOption]] = {_key(cat.label): cat for cat in categories}
        by_name: dict[str, list[CategoryOption]] = {}
        for cat in categories:
            by_name.setdefault(_key(cat.name), []).append(cat)
        for key, cats in by_name.items():
            if key not in self._index:  # the full label always decides first
                self._index[key] = cats[0] if len(cats) == 1 else None

    def find(self, name: str) -> Optional[CategoryOption]:
        name = re.sub(r"\s*\(transfer\)\s*$", "", html.unescape(name or ""), flags=re.I)
        tries = [name]
        # What follows the last separator, when the group came written another way.
        parts = re.split(r"\s*(?:>|/|:|\||→|»| - | – )\s*", name)
        if len(parts) > 1:
            tries.append(parts[-1])
        for text in tries:
            key = _key(text)
            if key in self._index:
                return self._index[key]
        for text in tries:
            key = _key(text)
            if len(key) < 4:
                continue
            close = difflib.get_close_matches(key, list(self._index), n=2, cutoff=0.85)
            found = {id(self._index[k]): self._index[k] for k in close if self._index[k] is not None}
            if len(found) == 1 and len(close) == len([k for k in close if self._index[k] is not None]):
                return next(iter(found.values()))
        return None


def _load_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("the answer is not JSON") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            raise ValueError("the answer is not JSON") from None
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    return data


def parse_answer(text: str, tx_ids: Sequence[str], categories: Sequence[CategoryOption]) -> list[Suggestion]:
    """Suggestions from an answer, one per transaction of the request.

    A transaction the model skipped, numbered wrong or put in a category that
    doesn't exist comes out without one: a category is never made up.
    Raises ValueError when the answer can't be read at all.
    """
    data = _load_json(text)
    if not isinstance(data.get("items"), list):
        raise ValueError("the answer has no items")
    index = _Categories(categories)
    found: dict[int, Suggestion] = {}
    for item in data["items"]:
        if not isinstance(item, dict):
            continue
        n = item.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(tx_ids) or n in found:
            continue
        name = item.get("category")
        category = index.find(name) if isinstance(name, str) else None
        try:
            confidence = float(item.get("confidence") or 0)
        except (TypeError, ValueError):
            confidence = 0.0
        proposed = item.get("new_category")
        proposed = one_line(proposed, 60) if isinstance(proposed, str) and not category else ""
        # A "new" category that is in the list after all is just that category.
        if proposed and index.find(proposed):
            category, proposed = index.find(proposed), ""
        # A name that is not in the list is shown as the model wrote it, never dropped.
        if not category and not proposed and isinstance(name, str):
            proposed = one_line(name, 60)
        found[n] = Suggestion(
            transaction_id=tx_ids[n - 1],
            category_id=category.id if category else None,
            category_label=category.label if category else None,
            confidence=max(0.0, min(1.0, confidence)) if category else 0.0,
            reason=one_line(str(item.get("reason") or ""), 300),
            new_category=proposed or None,
        )
    return [found.get(n) or Suggestion(tx_ids[n - 1], None, None, 0.0, "") for n in range(1, len(tx_ids) + 1)]


def flag_note(tag: str, suggestion: Suggestion) -> str:
    """What the person reads in the flagged list, in at most 500 characters.

    `[ai 92%] reason` for an applied category (a low number is a guess);
    `[ai +] "Name": reason` when no category fits and the model proposes a
    new one; `[ai ?] reason` when it had nothing; `[ai 40%?] "Name": reason`
    for a category held back by the minimum confidence. The prefix is the tag
    and a symbol, so it reads the same in any language.
    """
    if suggestion.applies:
        text = f"[{tag} {round(suggestion.confidence * 100)}%] {suggestion.reason}"
    elif suggestion.held and suggestion.category_id is not None:
        name = suggestion.category_label or ""
        text = f'[{tag} {round(suggestion.confidence * 100)}%?] "{name}": {suggestion.reason}'
    elif suggestion.new_category:
        text = f'[{tag} +] "{suggestion.new_category}": {suggestion.reason}'
    else:
        text = f"[{tag} ?] {suggestion.reason}"
    return text.strip()[:500]
