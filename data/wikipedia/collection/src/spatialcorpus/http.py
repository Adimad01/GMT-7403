"""Rate-limited HTTP client with retries, exponential backoff and an optional gzip cache.

Every network call of the pipeline goes through ApiClient so that
(1) rate limits are respected per service, (2) transient errors
(429, 5xx, timeouts, MediaWiki maxlag) are retried with backoff and
Retry-After, (3) responses can be cached on disk to make runs resumable.
"""
from __future__ import annotations

import gzip
import json
import random
import time
from pathlib import Path

import requests

from .common import CACHE, log_event, sha1


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, name: str, cfg: dict, min_interval: float, cache: bool = False):
        self.name = name
        self.min_interval = min_interval
        self.timeout = cfg["http"]["timeout_s"]
        self.max_retries = cfg["http"]["max_retries"]
        self.backoff_base = cfg["http"]["backoff_base_s"]
        self.backoff_max = cfg["http"]["backoff_max_s"]
        self.session = requests.Session()
        contact = cfg["http"].get("contact_url")
        ua = cfg["http"]["user_agent"].replace("{contact}", f"; {contact}" if contact else "")
        self.session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip"})
        self._last = 0.0
        self.cache_dir = (CACHE / name) if cache else None
        self.n_requests = 0
        self.n_cache_hits = 0

    # ------------------------------------------------------------------ cache
    def _cache_path(self, key: str) -> Path:
        h = sha1(key)
        return self.cache_dir / h[:2] / f"{h}.json.gz"

    def _cache_get(self, key: str):
        if not self.cache_dir:
            return None
        p = self._cache_path(key)
        if p.exists():
            try:
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    self.n_cache_hits += 1
                    return json.load(f)
            except Exception:
                return None
        return None

    def _cache_put(self, key: str, obj) -> None:
        if not self.cache_dir:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        tmp.replace(p)

    # --------------------------------------------------------------- request
    def _wait(self):
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def request_json(self, url: str, params: dict | None = None, data: dict | None = None,
                     cache_key: str | None = None, method: str = "GET", accept_status=(200,)):
        if cache_key:
            hit = self._cache_get(cache_key)
            if hit is not None:
                return hit
        last_err = None
        for attempt in range(self.max_retries):
            self._wait()
            try:
                self.n_requests += 1
                if method == "POST":
                    r = self.session.post(url, params=params, data=data, timeout=self.timeout)
                else:
                    r = self.session.get(url, params=params, timeout=self.timeout)
                if r.status_code in accept_status:
                    try:
                        obj = r.json()
                    except ValueError:
                        raise ApiError(f"non-JSON body: {r.text[:200]!r}")
                    if isinstance(obj, dict) and obj.get("error", {}).get("code") == "maxlag":
                        raise ApiError("maxlag")
                    if cache_key:
                        self._cache_put(cache_key, obj)
                    return obj
                if r.status_code == 404:
                    return None
                retry_after = r.headers.get("Retry-After")
                last_err = f"HTTP {r.status_code}: {r.text[:160]!r}"
                wait = float(retry_after) if retry_after and retry_after.isdigit() else None
            except (requests.RequestException, ApiError) as ex:
                last_err = f"{type(ex).__name__}: {ex}"
                wait = None
            if wait is None:
                wait = min(self.backoff_max, self.backoff_base * (2 ** attempt)) * (0.75 + 0.5 * random.random())
            log_event("api_retries", service=self.name, url=url, attempt=attempt + 1, error=last_err, wait_s=round(wait, 1))
            time.sleep(wait)
        log_event("api_failures", service=self.name, url=url, params=params if params else None,
                  data=(str(data)[:300] if data else None), error=last_err)
        raise ApiError(f"{self.name}: giving up after {self.max_retries} attempts: {last_err}")
