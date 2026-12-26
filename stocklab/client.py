"""Native HiThink Fuyao REST client and A-share symbol utilities."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import requests

from stocklab.config import get_config

LOG = logging.getLogger(__name__)
SHANGHAI = ZoneInfo("Asia/Shanghai")

ETF_PREFIXES = ("51", "52", "56", "58", "15", "16", "18")
_SH_STOCK_PREFIXES = ("60", "68")
_SZ_STOCK_PREFIXES = ("00", "30")
_BJ_STOCK_PREFIXES = ("4", "8", "92")


class DataFetchError(RuntimeError):
    """Raised when market data cannot be retrieved or validated. Never embeds API keys."""


def _extract_code6(raw: str) -> tuple[str, str | None]:
    text = (raw or "").strip().upper()
    m = re.fullmatch(r"(\d{6})(?:\.(SH|SZ|BJ))?", text)
    if m:
        return m.group(1), m.group(2)
    m2 = re.fullmatch(r"(SH|SZ|BJ)(\d{6})", text)
    if m2:
        return m2.group(2), m2.group(1)
    return text, None


def is_etf_code(code: str) -> bool:
    """Identify domestic exchange-traded funds by 6-digit prefix."""
    code6, _ = _extract_code6(code)
    return len(code6) == 6 and code6.isdigit() and code6.startswith(ETF_PREFIXES)


def normalize_symbol(code: str) -> str:
    """Normalize a 6-digit A-share or domestic ETF ticker to ``XXXXXX.SH|SZ|BJ``."""
    code6, explicit_ex = _extract_code6(code)
    if not re.fullmatch(r"\d{6}", code6):
        raise ValueError("仅支持普通 A 股和场内 ETF")
    if code6.startswith(_SH_STOCK_PREFIXES) or code6.startswith(("51", "52", "56", "58")):
        inferred = "SH"
    elif code6.startswith(_SZ_STOCK_PREFIXES) or code6.startswith(("15", "16", "18")):
        inferred = "SZ"
    elif code6.startswith(_BJ_STOCK_PREFIXES):
        inferred = "BJ"
    else:
        raise ValueError("仅支持普通 A 股和场内 ETF")
    ex = explicit_ex or inferred
    if ex != inferred:
        raise ValueError("证券代码与交易所后缀不匹配")
    return f"{code6}.{ex}"


def date_to_ms(date_str: str, *, end_of_day: bool = False) -> int:
    """Convert YYYY-MM-DD in Asia/Shanghai into epoch milliseconds."""
    moment = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=SHANGHAI)
    if end_of_day:
        moment = moment + timedelta(days=1) - timedelta(milliseconds=1)
    return int(moment.timestamp() * 1000)


class HiThinkClient:
    """Thin, zero-leakage HTTP client for HiThink Fuyao ``/api/*`` endpoints."""

    def __init__(self, api_key: str, *, base_url: str | None = None, timeout: float = 10.0) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or get_config().hithink_base_url or "https://fuyao.aicubes.cn").rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _date_to_ms(date_str: str, *, end_of_day: bool = False) -> int:
        return date_to_ms(date_str, end_of_day=end_of_day)

    def request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise DataFetchError("HiThink not configured")
        rel = path if path.startswith("/") else f"/{path}"
        url = f"{self.base_url}{rel}"
        headers = {"X-api-key": self.api_key, "Accept": "application/json"}
        for attempt in range(2):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout,
                    allow_redirects=False,
                )
            except requests.Timeout as exc:
                if attempt == 0:
                    time.sleep(0.2)
                    continue
                raise DataFetchError("HiThink request timed out") from exc
            except requests.RequestException as exc:
                if attempt == 0:
                    time.sleep(0.2)
                    continue
                raise DataFetchError("HiThink request failed") from exc

            if 300 <= resp.status_code < 400:
                raise DataFetchError("Refusing redirect on authenticated request")
            if resp.status_code == 429:
                raise DataFetchError("HiThink rate limit (daily_limited)")
            if resp.status_code >= 500 and attempt == 0:
                time.sleep(0.25)
                continue
            if resp.status_code != 200:
                raise DataFetchError(f"HiThink HTTP {resp.status_code}")

            try:
                payload = resp.json()
            except ValueError as exc:
                raise DataFetchError("HiThink returned invalid JSON") from exc
            if not isinstance(payload, dict):
                raise DataFetchError("HiThink response is not an object")

            code = payload.get("code")
            if code == 0:
                return payload
            msg = str(payload.get("message") or "")
            if code == 4001 or "daily" in msg.lower() or "quota" in msg.lower():
                raise DataFetchError("HiThink rate limit (daily_limited)")
            if code in {5001, 5002, 5003} and attempt == 0:
                time.sleep(0.25)
                continue
            LOG.warning("HiThink business error: path=%s code=%s", rel, code)
            raise DataFetchError(f"HiThink error ({code})")
        raise DataFetchError("HiThink request failed")

    # Alias for seamless internal compatibility
    _request = request
