"""What the plugin reads from and writes to Securo, through its public API.

The token is the one Securo mints for the connection, limited to the scopes
the manifest declares (`transactions:write`, `categories:read`). Nothing here
touches Securo's database or internals, so a new Securo version only breaks
the plugin if it changes its public API.

Tags in Securo are hashtags in a transaction's notes. The plugin's tag marks
every row the model has already looked at, which is the whole memory it
needs: a tagged row is never sent again, and removing the tag from a row
(with its category) sends it once more.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Iterator, Optional

from aicat import core
from aicat.http import Transport, send, urllib_transport

PAGE = 500
#: Pages of uncategorized rows read in one run (rows already tagged are skipped, so some depth is needed).
MAX_PAGES = 20
#: Recent categorized rows looked at to pick the examples.
EXAMPLE_ROWS = 2000
#: Rows Securo owns the category of: a mortgage payment's principal part.
SKIP_SOURCES = {"mortgage_principal"}

#: The characters Securo reads as part of a hashtag (`_TAG_CHAR_CLASS` in its transaction service).
_TAG = re.compile(r"#[\wÀ-ž-]+")
TAG_NAME = re.compile(r"^[\wÀ-ž-]{1,30}$")


class SecuroError(Exception):
    pass


def has_tag(notes: Optional[str], tag: str) -> bool:
    wanted = f"#{tag}".casefold()
    return any(found.casefold() == wanted for found in _TAG.findall(notes or ""))


def own_note(tx: dict, tag: str) -> bool:
    """The row is flagged with a note the plugin wrote, not one of the person's."""
    return bool(tx.get("is_flagged")) and str(tx.get("flag_note") or "").startswith(f"[{tag} ")


def unanswered(tx: dict, tag: str) -> bool:
    """The plugin's note says the model had no answer (`[ai ?]`)."""
    return bool(tx.get("is_flagged")) and str(tx.get("flag_note") or "").startswith(f"[{tag} ?]")


class Securo:
    def __init__(self, api_url: str, token: str, workspace_id: str = "", transport: Transport = urllib_transport):
        if not api_url or not token:
            raise SecuroError("Securo gave the plugin no API token; remove the connection and add it again")
        self._base = api_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        if workspace_id:
            self._headers["X-Workspace-Id"] = workspace_id
        self._transport = transport

    def _call(self, method: str, path: str, payload: Any = None, **query: Any) -> Any:
        url = self._base + path
        if query:
            url += "?" + urllib.parse.urlencode({k: str(v).lower() if isinstance(v, bool) else v for k, v in query.items()})
        status, data = send(self._transport, method, url, self._headers, payload, timeout=30.0)
        if status >= 400:
            detail = data.get("detail") if isinstance(data, dict) else None
            raise SecuroError(
                f"Securo answered HTTP {status} on {method} {path}" + (f": {core.one_line(str(detail), 150)}" if detail else "")
            )
        return data

    # -- reading ------------------------------------------------------------

    def categories(self) -> list[core.CategoryOption]:
        """The categories a transaction can take, in the order the app shows them."""
        groups = self._call("GET", "/category-groups")
        names = {g["id"]: g["name"] for g in groups or [] if isinstance(g, dict) and not g.get("is_hidden")}
        order = {group_id: position for position, group_id in enumerate(names)}
        rows = [
            c for c in self._call("GET", "/categories") or []
            if isinstance(c, dict) and not c.get("is_hidden") and not c.get("is_ignored")
            # A category in a hidden group is hidden with it.
            and (c.get("group_id") is None or c["group_id"] in names)
        ]
        rows.sort(key=lambda c: (order.get(c.get("group_id"), len(order)), core.fold(c["name"])))
        return [
            core.CategoryOption(c["id"], c["name"], names.get(c.get("group_id")), bool(c.get("treat_as_transfer")))
            for c in rows
        ]

    def _pages(self, max_rows: int, **query: Any) -> Iterator[dict]:
        seen = 0
        for page in range(1, MAX_PAGES + 1):
            data = self._call("GET", "/transactions", page=page, limit=PAGE, workspace_only=True, **query)
            items = data.get("items") if isinstance(data, dict) else None
            for item in items or []:
                yield item
            seen += len(items or [])
            if not items or len(items) < PAGE or seen >= max_rows:
                return

    def candidates(
        self, tag: str, limit: int, again: bool = False, only_again: bool = False
    ) -> tuple[list[core.TxLine], dict[str, dict]]:
        """Up to `limit` rows with no category that the model hasn't seen, newest first.

        Left out: rows split across categories, transfer legs, ignored rows,
        other people's shared expenses and rows Securo categorizes itself.
        Also returns each row as Securo sent it, by id. With `again`, rows the
        model saw and left with no category (its own note still on them) are
        included once more; with `only_again`, nothing else is.
        """
        lines: list[core.TxLine] = []
        raw: dict[str, dict] = {}
        for tx in self._pages(MAX_PAGES * PAGE, uncategorized=True, exclude_ignored=True):
            if (
                tx.get("category_id")
                or tx.get("has_category_lines")
                or tx.get("transfer_pair_id")
                or tx.get("is_ignored")
                or tx.get("is_shared")
                or tx.get("source") in SKIP_SOURCES
                or (has_tag(tx.get("notes"), tag) and not (again and unanswered(tx, tag)))
                or (only_again and not has_tag(tx.get("notes"), tag))
            ):
                continue
            raw[tx["id"]] = tx
            lines.append(
                core.TxLine(
                    id=tx["id"],
                    date=str(tx.get("date") or ""),
                    description=tx.get("description") or "",
                    amount=f"{abs(float(tx.get('amount') or 0)):.2f}",
                    currency=tx.get("currency") or "",
                    type=tx.get("type") or "debit",
                    provider_category=tx.get("provider_category"),
                )
            )
            if len(lines) >= limit:
                break
        return lines, raw

    def examples(self, tag: str, labels: dict[str, str]) -> list[core.Example]:
        """How the person classified recent rows, one per distinct description.

        A category the model applied and the person hasn't reviewed yet (the
        row still carries the tag and the flag) is not an example: the model
        would be learning from itself.
        """

        def rows() -> Iterator[tuple[str, str, str]]:
            for tx in self._pages(EXAMPLE_ROWS, exclude_ignored=True):
                label = labels.get(tx.get("category_id") or "")
                if not label or tx.get("has_category_lines"):
                    continue
                if tx.get("is_flagged") and has_tag(tx.get("notes"), tag):
                    continue
                yield tx.get("description") or "", tx.get("type") or "debit", label

        return core.pick_examples(rows())

    # -- writing ------------------------------------------------------------

    def apply(self, tx: dict, tag: str, suggestion: core.Suggestion) -> None:
        """Write one suggestion on its row: the category the model chose, and the flag.

        A row the person already flagged keeps their note.
        """
        body: dict[str, Any] = {}
        if suggestion.applies:
            body["category_id"] = suggestion.category_id
        if not (tx.get("is_flagged") and tx.get("flag_note")) or own_note(tx, tag):
            body["is_flagged"] = True
            body["flag_note"] = core.flag_note(tag, suggestion)
        if body:
            self._call("PATCH", f"/transactions/{tx['id']}", body)

    def add_tag(self, transaction_ids: list[str], tag: str) -> None:
        if transaction_ids:
            self._call("PATCH", "/transactions/bulk-add-tags", {"transaction_ids": transaction_ids, "tags": [tag]})
