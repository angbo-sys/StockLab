"""Lightweight standalone configuration loader for StockLab."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
                val = val[1:-1]
            if key:
                values[key] = val
    except OSError:
        pass
    return values


def _env_lookup(file_vals: dict[str, str], *names: str, default: str = "") -> str:
    for name in names:
        if name in os.environ:
            return os.environ[name].strip()
    for name in names:
        if name in file_vals:
            return file_vals[name].strip()
    return default


@dataclass(frozen=True)
class Settings:
    hithink_finance_api_key: str
    hithink_base_url: str
    cache_dir: Path
    news_max_age_days: int
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    alert_webhook_url: str
    host: str
    port: int
    enable_realtime_quote: bool = False


def get_config() -> Settings:
    env_path_raw = os.environ.get("ENV_FILE")
    env_path = Path(env_path_raw) if env_path_raw else (ROOT / ".env")
    file_vals = _parse_env_file(env_path)

    api_key = _env_lookup(file_vals, "HITHINK_FINANCE_API_KEY", "HITHINK_API_KEY")
    base_url = _env_lookup(file_vals, "HITHINK_BASE_URL", default="https://fuyao.aicubes.cn").rstrip("/")

    cache_raw = _env_lookup(file_vals, "STOCKLAB_CACHE_DIR")
    cache_dir = Path(cache_raw).expanduser().resolve() if cache_raw else (ROOT / "data" / "close_cache")

    try:
        news_days = max(1, int(_env_lookup(file_vals, "NEWS_MAX_AGE_DAYS", default="7")))
    except ValueError:
        news_days = 7

    deepseek_key = _env_lookup(file_vals, "DEEPSEEK_API_KEY")
    llm_key = _env_lookup(file_vals, "LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")
    default_llm_base = "https://api.deepseek.com/v1" if (deepseek_key and llm_key == deepseek_key) else "https://api.openai.com/v1"
    default_llm_model = "deepseek-chat" if (deepseek_key and llm_key == deepseek_key) else "gpt-4o-mini"
    llm_base = _env_lookup(file_vals, "LLM_BASE_URL", "OPENAI_BASE_URL", default=default_llm_base).rstrip("/")
    llm_model = _env_lookup(file_vals, "LLM_MODEL", default=default_llm_model)

    webhook = _env_lookup(file_vals, "ALERT_WEBHOOK_URL", "WEBHOOK_URL")
    host = _env_lookup(file_vals, "STOCKLAB_HOST", "HOST", "WEBUI_HOST", default="127.0.0.1")
    try:
        port = int(_env_lookup(file_vals, "STOCKLAB_PORT", "PORT", "WEBUI_PORT", default="8018"))
    except ValueError:
        port = 8018

    return Settings(
        hithink_finance_api_key=api_key,
        hithink_base_url=base_url,
        cache_dir=cache_dir,
        news_max_age_days=news_days,
        llm_api_key=llm_key,
        llm_base_url=llm_base,
        llm_model=llm_model,
        alert_webhook_url=webhook,
        host=host,
        port=port,
    )
