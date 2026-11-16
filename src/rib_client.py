"""Shared HTTP client for the unofficial rib.gg backend API."""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urlencode

import requests


DEFAULT_BASE_URL = "https://be-prod.rib.gg/v1"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}


class RibApiError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str | None = None,
        body_preview: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url
        self.body_preview = body_preview


class RibClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        delay: float = 0.5,
        timeout: int = 30,
        max_retries: int = 5,
        session: requests.Session | None = None,
    ) -> None:
        env_base = os.environ.get("RIB_API_BASE", "").strip()
        self.base_url = (base_url or env_base or DEFAULT_BASE_URL).rstrip("/")
        self.delay = delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self._last_request_at = 0.0

    def _throttle(self) -> None:
        if self.delay <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        query = self._normalize_params(params)
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self.session.get(url, params=query, timeout=self.timeout)
                self._last_request_at = time.monotonic()
            except requests.RequestException as exc:
                last_error = exc
                # Connection/DNS/SSL failures rarely recover within one run.
                if isinstance(
                    exc,
                    (
                        requests.exceptions.ConnectionError,
                        requests.exceptions.SSLError,
                        requests.exceptions.Timeout,
                    ),
                ):
                    time.sleep(min(1.5 * (attempt + 1), 8))
                    if attempt >= min(2, self.max_retries - 1):
                        break
                    continue
                time.sleep(min(2**attempt, 30))
                continue

            if resp.status_code in {429, 500, 502, 503, 504}:
                last_error = RibApiError(
                    f"retryable status {resp.status_code}",
                    status_code=resp.status_code,
                    url=resp.url,
                    body_preview=" ".join(resp.text[:300].split()),
                )
                time.sleep(min(2**attempt, 30))
                continue

            if not resp.ok:
                raise RibApiError(
                    f"RIB request failed with status {resp.status_code}",
                    status_code=resp.status_code,
                    url=resp.url,
                    body_preview=" ".join(resp.text[:300].split()),
                )

            content_type = (resp.headers.get("content-type") or "").lower()
            if "json" not in content_type and not resp.text.lstrip().startswith(("{", "[")):
                raise RibApiError(
                    "RIB response was not JSON",
                    status_code=resp.status_code,
                    url=resp.url,
                    body_preview=" ".join(resp.text[:300].split()),
                )

            try:
                return resp.json()
            except ValueError as exc:
                raise RibApiError(
                    "Failed to decode RIB JSON response",
                    status_code=resp.status_code,
                    url=resp.url,
                    body_preview=" ".join(resp.text[:300].split()),
                ) from exc

        if isinstance(last_error, RibApiError):
            raise last_error
        raise RibApiError(f"RIB request failed after retries: {last_error}") from last_error

    @staticmethod
    def _normalize_params(params: dict[str, Any] | None) -> list[tuple[str, str]] | None:
        if not params:
            return None

        pairs: list[tuple[str, str]] = []
        for key, value in params.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                for item in value:
                    if item is None:
                        continue
                    pairs.append((key, str(item).lower() if isinstance(item, bool) else str(item)))
            elif isinstance(value, bool):
                pairs.append((key, str(value).lower()))
            else:
                pairs.append((key, str(value)))
        return pairs

    def paginate(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        take: int = 50,
        start: int = 0,
        max_pages: int | None = None,
    ) -> list[Any]:
        """Fetch all pages from endpoints that return {data, meta:{total,start,results}}."""
        collected: list[Any] = []
        cursor = start
        pages = 0
        base_params = dict(params or {})

        while True:
            page_params = {**base_params, "take": take, "start": cursor}
            payload = self.get_json(path, page_params)
            pages += 1

            if isinstance(payload, list):
                batch = payload
                total = cursor + len(batch)
            elif isinstance(payload, dict):
                data = payload.get("data", payload)
                if isinstance(data, list):
                    batch = data
                else:
                    batch = []
                meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
                total = int(meta.get("total", cursor + len(batch)))
            else:
                raise RibApiError(f"Unexpected paginated payload type: {type(payload).__name__}")

            collected.extend(batch)
            cursor += len(batch)

            if not batch or cursor >= total:
                break
            if max_pages is not None and pages >= max_pages:
                break

        return collected

    def list_events(
        self,
        *,
        query: str | None = None,
        take: int = 50,
        has_series: bool = True,
        sort: str = "startDate",
        sort_ascending: bool = False,
        max_pages: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "sort": sort,
            "sortAscending": sort_ascending,
            "hasSeries": has_series,
        }
        if query:
            params["query"] = query
        if extra_params:
            params.update(extra_params)
        rows = self.paginate("events", params=params, take=take, max_pages=max_pages)
        return [row for row in rows if isinstance(row, dict)]

    def list_series_for_event(
        self,
        event_id: int,
        *,
        completed: bool = True,
        take: int = 50,
        max_pages: int | None = None,
    ) -> list[dict[str, Any]]:
        # Array query style used by valorantr / rib frontend: eventIds[]=...
        params = {
            "eventIds[]": [event_id],
            "completed": completed,
        }
        rows = self.paginate("series", params=params, take=take, max_pages=max_pages)
        return [row for row in rows if isinstance(row, dict)]

    def get_series(self, series_id: int) -> dict[str, Any]:
        payload = self.get_json(f"series/{series_id}")
        if not isinstance(payload, dict):
            raise RibApiError(f"series/{series_id} did not return an object")
        return payload

    def get_match_details(self, match_id: int) -> dict[str, Any]:
        payload = self.get_json(f"matches/{match_id}/details")
        if not isinstance(payload, dict):
            raise RibApiError(f"matches/{match_id}/details did not return an object")
        return payload

    def get_maps(self) -> list[dict[str, Any]]:
        for path in ("maps", "maps/all"):
            try:
                payload = self.get_json(path)
            except RibApiError:
                continue
            if isinstance(payload, list):
                return [row for row in payload if isinstance(row, dict)]
            if isinstance(payload, dict):
                data = payload.get("data", payload)
                if isinstance(data, list):
                    return [row for row in data if isinstance(row, dict)]
                # Maybe {id: name} style
                if all(isinstance(k, str) and str(k).isdigit() for k in payload.keys()):
                    return [{"id": int(k), "name": v} for k, v in payload.items()]
        return []


def build_query_string(params: dict[str, Any]) -> str:
    pairs = RibClient._normalize_params(params) or []
    return urlencode(pairs)
