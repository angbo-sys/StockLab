"""Optional OpenAI-compatible JSON completion client + overnight macro & webhook helpers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import requests

from stocklab.config import get_config

LOG = logging.getLogger(__name__)


class OpenAICompatibleAnalyzer:
    """Zero-bloat OpenAI-compatible chat completions wrapper (DeepSeek / OpenAI / Qwen / Ollama)."""

    def __init__(self) -> None:
        cfg = get_config()
        self.api_key = cfg.llm_api_key
        self.base_url = cfg.llm_base_url
        self.model = cfg.llm_model

    def is_available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def complete_json(self, prompt: str, opts: dict[str, Any] | None = None) -> tuple[str, str, dict]:
        if not self.is_available():
            raise RuntimeError("LLM not configured")
        opts = opts or {}
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(opts.get("temperature", 0.15)),
            "max_tokens": int(opts.get("max_tokens", 1400)),
        }
        if opts.get("close_json"):
            body["response_format"] = {"type": "json_object"}
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=float(opts.get("timeout", 30)),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"LLM HTTP {resp.status_code}")
        data = resp.json()
        text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        return str(text), str(data.get("model") or self.model), {}

    # Alias for unit-test & caller compatibility
    _call_litellm = complete_json


@dataclass
class CrossAssetQuote:
    status: str
    name: str
    value: float | None = None
    change_pct: float | None = None
    as_of: str | None = None


_YAHOO_TICKERS = {
    "IXIC": "^IXIC",
    "SPX": "^GSPC",
    "HSI": "^HSI",
    "HSTECH": "3033.HK",
    "USDCNH": "CNH=X",
    "VIX": "^VIX",
}


def fetch_overnight_quotes(symbols: dict[str, tuple[str, str]], timeout: float = 4.5) -> dict[str, CrossAssetQuote]:
    """Fetch lightweight overnight global macro quotes via Yahoo v8 chart JSON (best-effort)."""
    out: dict[str, CrossAssetQuote] = {}
    headers = {"User-Agent": "Mozilla/5.0 StockLab/1.0"}
    for key, (yf_sym, label) in symbols.items():
        ticker = _YAHOO_TICKERS.get(key, yf_sym)
        if not ticker:
            continue
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            resp = requests.get(url, params={"range": "5d", "interval": "1d"}, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                continue
            res = (((resp.json().get("chart") or {}).get("result")) or [None])[0] or {}
            meta = res.get("meta") or {}
            closes = [c for c in ((((res.get("indicators") or {}).get("quote")) or [{}])[0].get("close") or []) if c is not None]
            price = meta.get("regularMarketPrice") or (closes[-1] if closes else None)
            prev = meta.get("chartPreviousClose") or meta.get("previousClose") or (closes[-2] if len(closes) >= 2 else None)
            if price is None or not prev:
                continue
            chg = (float(price) / float(prev) - 1.0) * 100.0
            out[key] = CrossAssetQuote(status="ok", name=label, value=float(price), change_pct=chg, as_of=None)
        except Exception as exc:  # noqa: BLE001
            LOG.debug("Overnight quote %s skipped: %s", key, type(exc).__name__)
    return out


def send_webhook_markdown(markdown_text: str, title: str = "StockLab 短线预警") -> bool:
    """Push markdown alert to optional generic Webhook (Feishu / DingTalk / WeCom / Bark / JSON)."""
    url = get_config().alert_webhook_url
    if not url or not url.startswith(("https://", "http://")):
        return False
    low = url.lower()
    if "feishu" in low or "larksuite" in low:
        payload: dict[str, Any] = {"msg_type": "text", "content": {"text": f"{title}\n{markdown_text}"}}
    elif "dingtalk" in low:
        payload = {"msgtype": "markdown", "markdown": {"title": title, "text": markdown_text}}
    elif "weixin.qq.com" in low:
        payload = {"msgtype": "markdown", "markdown": {"content": markdown_text}}
    else:
        payload = {"title": title, "body": markdown_text, "text": markdown_text}
    try:
        resp = requests.post(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=4.0,
        )
        return 200 <= resp.status_code < 300
    except requests.RequestException:
        return False
