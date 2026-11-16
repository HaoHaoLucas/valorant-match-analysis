import argparse
import json
from datetime import datetime, timezone
from typing import Any

import requests


DEFAULT_URLS = [
    "https://rib.gg/",
    "https://www.rib.gg/",
    "https://www.rib.gg/2d/series/100315/map/1?round=1",
    "https://be-prod.rib.gg/v1/matches/100315/details",
    "https://be-prod.rib.gg/v1/series/100315",
]


def check_url(url: str, timeout: int) -> dict[str, Any]:
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        body_preview = " ".join(resp.text[:300].split())
        return {
            "url": url,
            "ok": resp.ok,
            "status_code": resp.status_code,
            "content_type": resp.headers.get("content-type"),
            "server": resp.headers.get("server"),
            "cf_ray": resp.headers.get("cf-ray"),
            "final_url": resp.url,
            "body_preview": body_preview,
        }
    except requests.RequestException as exc:
        return {
            "url": url,
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check RIB frontend and API reachability")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--url", action="append", dest="urls", help="Extra URL to check")
    args = parser.parse_args()

    urls = DEFAULT_URLS + (args.urls or [])
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "results": [check_url(url, args.timeout) for url in urls],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
