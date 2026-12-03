"""One HTTP call, standard library only.

urllib honours HTTPS_PROXY (the runner's egress proxy, the plugin's only way
out) and NO_PROXY (Securo's own API, reached over the internal network).
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Callable

from aicat import __version__

USER_AGENT = f"securo-ai-categorizer/{__version__} (+https://github.com/augustaklug/securo-ai-categorizer)"

#: (method, url, headers, body, timeout seconds) -> (status, parsed JSON or None). Swapped in tests.
Transport = Callable[[str, str, dict, "bytes | None", float], "tuple[int, Any]"]


class Unreachable(Exception):
    """No answer: the host couldn't be reached or took too long."""

    def __init__(self, message: str, *, timed_out: bool = False):
        super().__init__(message)
        self.timed_out = timed_out


def urllib_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float) -> tuple[int, Any]:
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (TimeoutError, socket.timeout):
        raise Unreachable("no answer in time", timed_out=True) from None
    except urllib.error.URLError as exc:
        timed_out = isinstance(exc.reason, (TimeoutError, socket.timeout))
        raise Unreachable(f"couldn't connect ({exc.reason.__class__.__name__})", timed_out=timed_out) from None
    except OSError as exc:
        raise Unreachable(f"couldn't connect ({exc.__class__.__name__})") from None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def send(
    transport: Transport, method: str, url: str, headers: dict, payload: Any = None, *, timeout: float = 30.0
) -> tuple[int, Any]:
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT, **headers}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode()
    return transport(method, url, headers, body, timeout)
