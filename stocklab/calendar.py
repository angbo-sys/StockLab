"""A-share trading calendar utilities backed by exchange_calendars (XSHG) with weekday fallback."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

LOG = logging.getLogger(__name__)
SHANGHAI = ZoneInfo("Asia/Shanghai")

try:
    import exchange_calendars as xcals

    _HAS_XCALS = True
except ImportError:
    xcals = None  # type: ignore[assignment]
    _HAS_XCALS = False

_EXCHANGE_MAP = {"cn": "XSHG", "hk": "XHKG", "us": "XNYS"}


@lru_cache(maxsize=4)
def _calendar(code: str):
    if not _HAS_XCALS:
        return None
    try:
        return xcals.get_calendar(code)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Calendar %s unavailable: %s", code, type(exc).__name__)
        return None


def get_trading_dates(market: str, start_date: date, end_date: date) -> pd.DatetimeIndex | None:
    """Return inclusive trading sessions in [start_date, end_date]."""
    if end_date < start_date:
        return pd.DatetimeIndex([])
    ex = _EXCHANGE_MAP.get(market or "cn", "XSHG")
    cal = _calendar(ex)
    if cal is not None:
        try:
            sessions = cal.sessions_in_range(start_date, end_date)
            return sessions.tz_localize(None).normalize()
        except Exception:  # noqa: BLE001
            pass
    return pd.bdate_range(start=start_date, end=end_date)


def get_next_trading_date(market: str, check_date: date) -> date | None:
    """Return the first trading session strictly after ``check_date``."""
    ex = _EXCHANGE_MAP.get(market or "cn", "XSHG")
    cal = _calendar(ex)
    if cal is not None:
        try:
            return cal.date_to_session(check_date + timedelta(days=1), direction="next").date()
        except Exception:  # noqa: BLE001
            pass
    nxt = check_date + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def get_effective_trading_date(market: str | None = "cn", current_time: datetime | None = None) -> date:
    """Return latest completed or active A-share session date in Asia/Shanghai."""
    now = current_time or datetime.now(SHANGHAI)
    if now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI)
    now = now.astimezone(SHANGHAI)
    today = now.date()

    ex = _EXCHANGE_MAP.get(market or "cn", "XSHG")
    cal = _calendar(ex)
    if cal is not None:
        try:
            if cal.is_session(today):
                if (now.hour, now.minute) < (15, 0):
                    return cal.previous_session(today).date()
                return today
            return cal.date_to_session(today, direction="previous").date()
        except Exception:  # noqa: BLE001
            pass

    d = today - timedelta(days=int(now.hour < 15))
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d
