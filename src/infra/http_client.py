from __future__ import annotations

import time
from typing import Any

import requests

from src.infra.config import load_settings

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def build_session(extra_headers: dict[str, str] | None = None) -> requests.Session:
    """Create a requests.Session immune to Windows system/registry proxies."""
    cfg = load_settings()["network"]
    s = requests.Session()
    # Critical: ignore Windows registry / env proxies to eliminate ProxyError
    s.trust_env = bool(cfg.get("trust_env", False))
    s.headers.update(DEFAULT_HEADERS)
    if extra_headers:
        s.headers.update(extra_headers)
    return s


def request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    backoff: float | None = None,
    encoding: str | None = None,
) -> requests.Response:
    cfg = load_settings()["network"]
    timeout = timeout if timeout is not None else float(cfg.get("timeout_sec", 10))
    max_retries = max_retries if max_retries is not None else int(cfg.get("max_retries", 3))
    backoff = backoff if backoff is not None else float(cfg.get("backoff_sec", 0.6))

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            if encoding:
                resp.encoding = encoding
            return resp
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"HTTP GET failed after {max_retries} attempts: {url} -> {last_err}")
