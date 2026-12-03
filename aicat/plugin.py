"""The routine Securo calls on a schedule: categorize what has no category yet.

One run, in order:

1. Check the model the person typed against the provider's own list (once
   per model; `?` lists the options instead of running).
2. Read the categories, the rows with no category the model hasn't seen, and
   how the person classified recent rows (the examples).
3. Send the rows in small groups, a few at a time. Each answer is written
   back at once: the category, a flag with the model's confidence and
   reason, and the tag that marks the row as seen. When no category fits,
   the note carries the one the model would create.
4. With a second model set, rows the first had no confident answer for go to
   it before being written.

Nothing is kept between runs but small counters (the routine's `state`):
the tag on each row is the memory.

Money. Every request is billed to the person's own key, so a run never
sends more than the daily limit allows, a row is sent to each model at most
twice (answers that can't be read are not retried forever), and a run that
only timed out raises, so Securo backs the schedule off.

Time. The plugin runner stops a call after PLUGINS_CALL_TIMEOUT (60 seconds
unless the instance raised it), whatever the routine asks for. The run reads
the limit it was given and stops sending while there is still time to write
what came back.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from aicat import core, providers
from aicat.http import Transport, Unreachable, urllib_transport
from aicat.securo_api import TAG_NAME, Securo, SecuroError

DEFAULT_TAG = "ai"
DEFAULT_DAILY_LIMIT = 500
MAX_DAILY_LIMIT = 20000
#: Requests in flight at once.
CONCURRENCY = 4
#: Transactions per request: few enough for the model to keep the numbering
#: straight and to answer well inside a short call, enough for the category
#: list not to dominate the cost.
CHUNK = 25
CHUNK_SHORT_CALL = 15
#: The runner's own default; assumed when the limit can't be read.
DEFAULT_CALL_SECONDS = 60
#: Kept at the end of a call to write what came back.
WRITE_MARGIN = 8.0
#: Not worth starting a request with less than this left.
MIN_REQUEST_SECONDS = 15.0
#: Times a row may come back unreadable (or not at all) before it is left to the person.
MAX_ATTEMPTS = 2
#: Rows remembered as failed once; the oldest are forgotten past this.
MAX_FAILED = 2000
#: Changes when a version should look again at rows an earlier one left with no category.
AGAIN = 3
#: The second look starts with this many rows; it goes on only if at least half got a category.
PROBE = 25


class NeedsAuth(Exception):
    """The provider refused the key. Securo asks the person to update it."""


class PluginError(Exception):
    """Anything else; the message is shown on the routine."""


def _call_seconds() -> float:
    """How long this call may run: the runner sets it as the process's CPU limit."""
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_CPU)
        if soft != resource.RLIM_INFINITY and soft > 0:
            return float(soft)
    except (ImportError, OSError, ValueError):
        pass
    return float(DEFAULT_CALL_SECONDS)


def _daily_limit(value: Any) -> int:
    text = str(value or "").strip()
    if not text:
        return DEFAULT_DAILY_LIMIT
    if not text.isdigit() or not 1 <= int(text) <= MAX_DAILY_LIMIT:
        raise PluginError(f"the daily limit must be a whole number from 1 to {MAX_DAILY_LIMIT}")
    return int(text)


def _min_confidence(value: Any) -> float:
    """The confidence a category needs to be applied, from 0 to 1. Empty: any, as before."""
    text = str(value or "").strip().rstrip("%").strip()
    if not text:
        return 0.0
    if not text.isdigit() or int(text) > 100:
        raise PluginError("the minimum confidence must be a whole number from 0 to 100")
    return int(text) / 100


def _tag(value: Any) -> str:
    tag = str(value or "").strip().lstrip("#") or DEFAULT_TAG
    if not TAG_NAME.match(tag):
        raise PluginError("the tag takes letters, digits, - and _ only (30 at most), with no spaces")
    return tag


#: A scheduled call comes a full interval after the last one; one that comes
#: sooner was asked for (Run now, or new values in the connection's form).
ASKED_FOR_WITHIN = dt.timedelta(minutes=50)
_RUN_AT = re.compile(r"^([01]?\d|2[0-3])[:hH]([0-5]\d)?(?:\s+(\S+))?$")
_OFFSET = re.compile(r"^(?:UTC|GMT)?([+-])(\d{1,2})(?::?([0-5]\d))?$", re.I)


def _zone(text: str) -> dt.tzinfo:
    """`-03:00`, `UTC-3` or a zone name such as America/Sao_Paulo; UTC when left out."""
    if not text or text.upper() in ("UTC", "GMT", "Z"):
        return dt.timezone.utc
    offset = _OFFSET.match(text)
    if offset:
        sign, hours, minutes = offset.group(1), int(offset.group(2)), int(offset.group(3) or 0)
        if hours > 14:
            raise PluginError("the time zone offset goes from -12:00 to +14:00")
        delta = dt.timedelta(hours=hours, minutes=minutes)
        return dt.timezone(-delta if sign == "-" else delta)
    try:
        import zoneinfo

        return zoneinfo.ZoneInfo(text)
    except Exception:  # an unknown name, or a server with no time zone data
        raise PluginError(
            f"couldn't use the time zone {text!r} on this server; type an offset instead, as in 06:00 -03:00"
        ) from None


def _run_at(value: Any) -> Optional[tuple[dt.time, dt.tzinfo]]:
    """The daily time the person chose, or None to run on every call."""
    text = str(value or "").strip()
    if not text:
        return None
    found = _RUN_AT.match(text)
    if not found:
        raise PluginError("the daily time is written as 06:00, or 06:00 -03:00 with a time zone")
    return dt.time(int(found.group(1)), int(found.group(2) or 0)), _zone(found.group(3) or "")


class Plugin:
    #: Swapped in tests.
    transport: Transport = staticmethod(urllib_transport)
    clock: Callable[[], float] = staticmethod(time.monotonic)
    today: Callable[[], str] = staticmethod(lambda: dt.datetime.now(dt.timezone.utc).date().isoformat())
    call_seconds: Callable[[], float] = staticmethod(_call_seconds)
    now: Callable[[], dt.datetime] = staticmethod(lambda: dt.datetime.now(dt.timezone.utc))

    def _asked_for(self, params: dict) -> bool:
        """Whether the person asked for this run, rather than the schedule.

        Securo doesn't say, but its schedule calls an hour after the last run
        at the earliest, so a call sooner than that is "Run now" or new values.
        """
        try:
            last = dt.datetime.fromisoformat(str(params.get("last_run_at")))
        except ValueError:
            return True  # the first run: the connection was just made
        if last.tzinfo is None:
            last = last.replace(tzinfo=dt.timezone.utc)
        return self.now() - last < ASKED_FOR_WITHIN

    def _wait_for(self, run_at: Optional[tuple[dt.time, dt.tzinfo]], asked: bool, state: dict) -> Optional[str]:
        """With a daily time set: the local day this run counts for, or None when it isn't time yet.

        Securo calls every hour; the run is the first call at or after the
        chosen time each day. A call the person asked for runs at any time and
        doesn't count as the day's run.
        """
        if run_at is None or asked:
            return ""
        at, zone = run_at
        local = self.now().astimezone(zone)
        day = local.date().isoformat()
        if local.time() < at or state.get("ran_on") == day:
            return None
        return day

    def _limit_reached(self, limit: int, run_at: Optional[tuple[dt.time, dt.tzinfo]]) -> PluginError:
        """What a person who pressed "Run now" reads when the day's rows are spent."""
        again = "00:00 UTC"
        if run_at is not None:
            midnight = (self.now() + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            local = midnight.astimezone(run_at[1])
            if local.utcoffset():
                again += f" ({local:%H:%M} in the daily time's zone)"
        return PluginError(
            f"daily limit reached: {limit} rows already sent today, so nothing was sent now. "
            f"It starts again at {again}; to send more today, raise the daily limit"
        )

    # -- entry point --------------------------------------------------------

    def routine(self, params: dict, context: Any) -> dict:
        started = self.clock()
        state = dict(params.get("state") or {})
        provider = providers.PROVIDERS.get(str(context.securo.get("integration") or ""))
        if provider is None:
            raise PluginError("this connection's provider is not one this version knows; update the plugin")
        api_key = str(context.secrets.get("api_key") or "").strip()
        if not api_key:
            raise NeedsAuth(f"fill in the {provider.label} API key")
        tag = _tag(context.config.get("tag"))
        limit = _daily_limit(context.config.get("daily_limit"))
        run_at = _run_at(context.config.get("run_at"))
        min_confidence = _min_confidence(context.config.get("min_confidence"))
        llm = providers.Client(provider, api_key, self.transport)

        try:
            model = self._model(llm, state, "model", "model", context.config.get("model"))
            strong = self._model(llm, state, "strong_model", "second model", context.config.get("strong_model"))
        except providers.ProviderError as exc:
            raise self._provider_failure(exc) from None
        if strong == model:
            strong = None

        asked = self._asked_for(params)
        day = self._wait_for(run_at, asked, state)
        if day is None:
            return {"state": state}

        today = self.today()
        if state.get("day") != today:
            state["day"], state["sent_today"] = today, 0
        room = limit - int(state.get("sent_today") or 0)
        if room <= 0:
            if asked:
                # Ending quietly would show as a run that worked, with nothing
                # categorized. The schedule's own calls stay quiet: an error
                # every hour would only back the routine off.
                raise self._limit_reached(limit, run_at)
            state["last"] = {"at": today, "note": "daily limit reached"}
            return self._done(state, day)

        try:
            securo = Securo(
                str(context.securo.get("api_url") or ""), str(context.securo.get("token") or ""),
                str(context.securo.get("workspace_id") or ""), self.transport,
            )
            categories = securo.categories()
            if not categories:
                raise PluginError("the workspace has no categories to choose from")
            # Once, after an update: rows an earlier version left with no category get another look.
            again = state.get("looked_again") != AGAIN
            probe = again and state.get("probe") != AGAIN
            if probe:
                # A few of those rows alone first: paying for all of them again
                # is only worth it if the answers now come out with a category.
                lines, raw = securo.candidates(tag, min(room, PROBE), again=True, only_again=True)
                if not lines:
                    again = probe = False
                    state["looked_again"] = state["probe"] = AGAIN
            if not probe:
                lines, raw = securo.candidates(tag, room, again=again)
            if not lines:
                state["looked_again"] = AGAIN
                state["last"] = {"at": today, "sent": 0}
                return self._done(state, day)
            examples = securo.examples(tag, {c.id: c.label for c in categories})
            run = _Run(
                self, llm, securo, state, tag, model, strong, categories, examples, raw, started, limit,
                min_confidence,
            )
            run.go(lines)
        except SecuroError as exc:
            raise PluginError(str(exc)) from None
        state["last"] = {"at": today, **run.summary()}
        if probe:
            if run.answered:
                state["probe"] = AGAIN
                if run.categorized * 2 < run.answered:
                    state["looked_again"] = AGAIN
                    state["last"]["note"] = "second look stopped: most rows still came back with no category"
        elif again and run.complete and len(lines) < room:
            # Only once every such row was written: a run cut short by time or
            # by the daily limit leaves the rest for the next one.
            state["looked_again"] = AGAIN
        if run.sent and not run.answered:
            # Nothing came back: say why, and let Securo back the schedule off
            # rather than pay for the same failure every round. The counters
            # are lost with the error, so the next run tries these rows again.
            raise run.failure or PluginError("no request got an answer")
        return self._done(state, day)

    @staticmethod
    def _done(state: dict, day: str) -> dict:
        if day:
            state["ran_on"] = day
        return {"state": state}

    # -- the model the person typed ---------------------------------------------

    def _model(
        self, llm: providers.Client, state: dict, field: str, label: str, typed: Any
    ) -> Optional[str]:
        """The model id to send. Checked against the provider's list once, then remembered."""
        typed = str(typed or "").strip()
        if not typed and field != "model":
            return None  # the second model is optional
        checked = state.get("checked") if isinstance(state.get("checked"), dict) else {}
        if typed and checked.get(field, {}).get("typed") == typed:
            return checked[field]["id"]
        try:
            models = llm.models()
        except Unreachable as exc:
            raise PluginError(f"couldn't reach {llm.provider.label}: {exc}") from None
        except providers.ProviderError as exc:
            if exc.kind in ("auth", "credits", "rate") or typed.startswith("?") or not typed:
                raise
            # The list is a courtesy: when it is down, the request itself tells whether the model exists.
            return typed
        try:
            model_id = providers.resolve_model(llm.provider, typed, models, field=label)
        except providers.ModelHelp as exc:
            raise PluginError(str(exc)) from None
        state["checked"] = {**checked, field: {"typed": typed, "id": model_id}}
        return model_id

    def _provider_failure(self, exc: providers.ProviderError) -> Exception:
        if exc.kind == "auth":
            return NeedsAuth(f"{exc}. Check the API key")
        if exc.kind == "credits":
            return PluginError(f"{exc}. The account is out of credit")
        if exc.kind == "rate":
            return PluginError(f"{exc}. The provider asked to slow down; the next run tries again")
        return PluginError(str(exc))


class _Run:
    """One run's sending and writing, against a deadline."""

    def __init__(
        self, plugin: Plugin, llm: providers.Client, securo: Securo, state: dict, tag: str, model: str,
        strong: Optional[str], categories: list[core.CategoryOption], examples: list[core.Example],
        raw: dict[str, dict], started: float, limit: int = MAX_DAILY_LIMIT, min_confidence: float = 0.0,
    ):
        self.limit = limit
        #: Below this, a category is named in the note instead of applied.
        self.min_confidence = min_confidence
        #: Rows waiting for the second model, already counted against the daily limit.
        self.reserved = 0
        self.plugin, self.llm, self.securo, self.state, self.tag = plugin, llm, securo, state, tag
        self.model, self.strong, self.categories, self.examples, self.raw = model, strong, categories, examples, raw
        seconds = plugin.call_seconds()
        self.deadline = started + seconds - WRITE_MARGIN
        self.chunk = CHUNK if seconds > 90 else CHUNK_SHORT_CALL
        self.sent = self.answered = self.categorized = self.unsure = 0
        self.cost = 0.0
        self.failure: Optional[Exception] = None
        self.stop = False
        #: Every row of the run was written.
        self.complete = True

    def _room(self) -> int:
        return self.limit - int(self.state.get("sent_today") or 0) - self.reserved

    def _left(self) -> float:
        return self.deadline - self.plugin.clock()

    def summary(self) -> dict:
        out = {"sent": self.sent, "categorized": self.categorized, "unsure": self.unsure}
        if self.cost:
            out["cost_usd"] = round(self.cost, 4)
        return out

    # -- sending --------------------------------------------------------------

    def go(self, lines: list[core.TxLine]) -> None:
        groups = core.chunks(lines, self.chunk)
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            for start in range(0, len(groups), CONCURRENCY):
                if self.stop or self._left() < MIN_REQUEST_SECONDS:
                    self.complete = False
                    break
                wave = groups[start : start + CONCURRENCY]
                timeout = self._left()
                results = list(pool.map(lambda g: self._ask(self.model, g, "low", timeout), wave))
                weak: list[core.TxLine] = []
                for group, suggestions in zip(wave, results):
                    weak.extend(self._settle(group, suggestions, final=self.strong is None))
                if weak and self.strong:
                    self._second_pass(pool, weak)

    def _second_pass(self, pool: ThreadPoolExecutor, weak: list[core.TxLine]) -> None:
        """Rows the first model had no confident answer for, sent to the second."""
        if self.stop or self._left() < MIN_REQUEST_SECONDS:
            self.complete = False
            self.reserved = 0
            return  # not written, so the next run starts them over
        if len(weak) > self.chunk * CONCURRENCY:
            self.complete = False
        self.reserved = 0
        groups = core.chunks(weak, self.chunk)[:CONCURRENCY]
        timeout = self._left()
        results = list(pool.map(lambda g: self._ask(self.strong, g, "medium", timeout), groups))
        for group, suggestions in zip(groups, results):
            self._settle(group, suggestions, final=True, second=True)

    def _ask(self, model: str, group: list[core.TxLine], effort: str, timeout: float) -> Optional[list[core.Suggestion]]:
        """One request. None when no answer could be read; the reason is kept in `failure`."""
        levels = self.state.setdefault("levels", {})
        user = core.build_user_prompt(self.categories, self.examples, group)
        try:
            answer = self.llm.complete(
                model, core.SYSTEM_PROMPT, user, level=int(levels.get(model, providers.FULL)), effort=effort,
                timeout=max(timeout, 5.0),
            )
            levels[model] = answer.level
            if answer.cost:
                self.cost += answer.cost
            return core.parse_answer(answer.text, [tx.id for tx in group], self.categories)
        except providers.ProviderError as exc:
            self.failure = self.plugin._provider_failure(exc)
            if exc.kind in ("auth", "credits", "rate"):
                self.stop = True  # the rest of the run would fail the same way
        except Unreachable as exc:
            hint = " Use a faster model, or raise PLUGINS_CALL_TIMEOUT on the Securo server." if exc.timed_out else ""
            self.failure = PluginError(f"{self.llm.provider.label}: {exc}.{hint}")
        except (providers.UnreadableAnswer, ValueError) as exc:
            self.failure = PluginError(f"couldn't read the answer of {model}: {exc}")
        return None

    # -- writing --------------------------------------------------------------

    def _settle(
        self, group: list[core.TxLine], suggestions: Optional[list[core.Suggestion]], *, final: bool,
        second: bool = False,
    ) -> list[core.TxLine]:
        """Write a group's answers; returns the rows that go to the second model instead."""
        if not second:
            self.sent += len(group)
        # Both passes count toward the daily limit: each is a billed request.
        self.state["sent_today"] = int(self.state.get("sent_today") or 0) + len(group)
        failed = self.state.setdefault("failed", {})
        if suggestions is None:
            self.complete = False
            if isinstance(self.failure, NeedsAuth) or self.stop:
                return []  # the key or the account, not these rows
            # Rows that keep getting no answer are left to the person, not sent forever.
            given_up = [tx for tx in group if int(failed.get(tx.id) or 0) + 1 >= MAX_ATTEMPTS]
            for tx in group:
                failed[tx.id] = int(failed.get(tx.id) or 0) + 1
            for tx in given_up:
                self._write(tx, core.Suggestion(tx.id, None, None, 0.0, ""))
            self.securo.add_tag([tx.id for tx in given_up], self.tag)
            for tx in given_up:
                failed.pop(tx.id, None)
            self.answered += len(given_up)  # settled, even if not by an answer
            while len(failed) > MAX_FAILED:
                failed.pop(next(iter(failed)))
            return []
        if not second:
            self.answered += len(group)
        weak: list[core.TxLine] = []
        done: list[str] = []
        for tx, suggestion in zip(group, suggestions):
            unsure = not suggestion.confident or suggestion.confidence < self.min_confidence
            if unsure and not final and self._room() > 0:
                # The second model is a billed request too: only while the daily limit has room.
                self.reserved += 1
                weak.append(tx)
                continue
            self._write(tx, suggestion)
            done.append(tx.id)
            failed.pop(tx.id, None)
        self.securo.add_tag(done, self.tag)
        return weak

    def _write(self, tx: core.TxLine, suggestion: core.Suggestion) -> None:
        if suggestion.category_id is not None and suggestion.confidence < self.min_confidence:
            suggestion = dataclasses.replace(suggestion, held=True)
        self.securo.apply(self.raw[tx.id], self.tag, suggestion)
        if suggestion.applies:
            self.categorized += 1
        else:
            self.unsure += 1


plugin = Plugin()
