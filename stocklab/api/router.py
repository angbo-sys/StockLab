"""Private, local close-research and strategy replay endpoints."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from stocklab.client import DataFetchError
from stocklab.services import close_market
from stocklab.services.close_data import cutoff, evidence, history, market, timeline_news
from stocklab.services.close_forensics import account_rolling_backtest, search_tickers, stock_five_gate_checkup
from stocklab.services.close_live import live_pulse
from stocklab.services.close_notify import (
    clear_journal,
    evaluate_account_brake,
    import_broker_records,
    load_alerts,
    record_journal_trade,
)
from stocklab.services.close_plans import diagnose_holdings, overnight_macro
from stocklab.services.close_report import build_facts, name_for
from stocklab.services.close_sentiment import (
    analyze as sentiment_analyze,
    apply_agent_themes,
    funnel_ledger,
    verify_auction,
    verify_night_veto,
    verify_opening,
)
from stocklab.services.close_strategies import registry, simulate, simulate_portfolio

router = APIRouter()
LOG = logging.getLogger(__name__)


class Replay(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    code: str = Field(pattern=r"^[0-9]{6}$")
    additional: list[Annotated[str, Field(pattern=r"^[0-9]{6}$")]] = Field(
        default_factory=list, max_length=5
    )
    strategy: str = Field(default="all", max_length=42)
    params: dict[str, int] = Field(default_factory=dict, max_length=20)
    start: date | None = None
    end: date | None = None
    capital: float = Field(default=100000, ge=100, le=1e10)
    fee_bp: float = Field(default=3, ge=0, le=200)
    slip_bp: float = Field(default=5, ge=0, le=200)
    tax_bp: float = Field(default=5, ge=0, le=200)
    rush_slip_bp: float = Field(default=0, ge=0, le=200)
    stop_loss_pct: float | None = Field(default=None, ge=0.5, le=50)
    trail_pct: float | None = Field(default=None, ge=1.0, le=80)
    weak_open_pct: float | None = Field(default=None, ge=-30, le=5)
    limit_pct: float | None = Field(default=None, ge=1, le=100)
    adjust: bool = Field(default=True)


class ThemeCluster(BaseModel):
    model_config = ConfigDict(extra="forbid")
    theme: str = Field(min_length=1, max_length=24)
    tags: list[Annotated[str, Field(min_length=1, max_length=30)]] = Field(min_length=1, max_length=30)
    logic: str = Field(default="", max_length=120)


class ThemeOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: date | None = None
    actor: str = Field(default="agent", max_length=40)
    clusters: list[ThemeCluster] = Field(min_length=1, max_length=20)


class HoldingItem(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    code: str = Field(pattern=r"^[0-9]{6}$")
    buy_date: date
    buy_price: float = Field(gt=0, le=1e6)
    shares: int = Field(default=1000, ge=100, le=10_000_000)
    initial_shares: int | None = Field(default=None, ge=100, le=10_000_000)
    realized_pnl: float = Field(default=0.0, ge=-1e9, le=1e9)
    pattern: str = Field(default="P1", max_length=10)


class HoldingsCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sentiment_state: str | None = Field(default=None, max_length=20)
    positions: list[HoldingItem] = Field(min_length=1, max_length=20)


class JournalTradeEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    code: str = Field(pattern=r"^[0-9]{6}$")
    name: str = Field(default="", max_length=20)
    pnl_pct: float = Field(ge=-99.0, le=500.0)
    pnl_yuan: float = Field(default=0.0, ge=-1e9, le=1e9)
    trade_date: date | None = None
    in_plan: bool | None = None
    note: str = Field(default="", max_length=60)


class JournalImportPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_text: str = Field(min_length=3, max_length=120_000)


@router.get("/strategies")
def strategies():
    entries, errors = registry()
    return {
        "items": [
            {"key": s.key, "name": s.name, "params": s.params, "version": s.version}
            for s in entries.values()
        ],
        "errors": errors,
        "cutoff": cutoff(),
    }


@router.get("/market")
def market_close():
    return market(cutoff())


@router.get("/sentiment")
def sentiment(day: date | None = None, refresh: bool = False, ai: bool = False):
    if day and day > cutoff():
        raise HTTPException(422, "日期包含未收盘交易日")
    try:
        return sentiment_analyze(day, refresh, ai=ai)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Close sentiment unavailable: error=%s", type(exc).__name__)
        raise HTTPException(
            503, "收盘情绪数据不可用：请确认已同步全市场日K或同花顺盘后数据已就绪。"
        ) from None


@router.post("/sentiment/themes")
def override_themes(req: ThemeOverride):
    if req.day and req.day > cutoff():
        raise HTTPException(422, "日期包含未收盘交易日")
    try:
        return apply_agent_themes(req.day, [c.model_dump() for c in req.clusters], actor=req.actor)
    except (DataFetchError, ValueError, TypeError, KeyError) as exc:
        LOG.warning("Theme override rejected: error=%s", type(exc).__name__)
        raise HTTPException(422, f"题材归并无效：{exc}") from None


@router.get("/auction")
def auction(day: date | None = None, refresh: bool = False):
    if day and day > cutoff():
        raise HTTPException(422, "计划日期须为已收盘交易日")
    try:
        return verify_auction(day, refresh=refresh)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Close auction check unavailable: error=%s", type(exc).__name__)
        raise HTTPException(503, str(exc) or "次日 9:25 集合竞价数据暂不可用") from None


@router.get("/opening")
def opening(day: date | None = None, refresh: bool = False):
    if day and day > cutoff():
        raise HTTPException(422, "计划日期须为已收盘交易日")
    try:
        return verify_opening(day, refresh=refresh)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Close 09:45 opening check unavailable: error=%s", type(exc).__name__)
        raise HTTPException(503, str(exc) or "次日 09:45 开盘承接快照暂不可用") from None


@router.post("/night-veto")
def night_veto(day: date | None = None, refresh: bool = True):
    if day and day > cutoff():
        raise HTTPException(422, "计划日期须为已收盘交易日")
    try:
        return verify_night_veto(day, refresh=refresh)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Night announcement veto scan failed: error=%s", type(exc).__name__)
        raise HTTPException(503, str(exc) or "晚间突发公告排雷扫描暂不可用") from None


@router.get("/overnight")
def overnight(day: date | None = None, refresh: bool = False):
    try:
        return overnight_macro(day, refresh=refresh)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Overnight macro snapshot failed: error=%s", type(exc).__name__)
        raise HTTPException(503, "隔夜外盘快照暂不可用") from None


@router.get("/ledger")
def ledger():
    try:
        return funnel_ledger()
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Funnel ledger computation failed: error=%s", type(exc).__name__)
        raise HTTPException(503, "无法汇总跨日漏斗绩效账本") from None


@router.get("/account-backtest")
def account_backtest(
    days: int = 250,
    capital: float = 100000.0,
    max_positions: int = 2,
):
    if not (20 <= days <= 750) or not (10000 <= capital <= 1e9) or not (1 <= max_positions <= 5):
        raise HTTPException(422, "账户回测参数超出有效范围")
    try:
        return account_rolling_backtest(days=days, capital=capital, max_positions=max_positions)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Account rolling backtest failed: error=%s", type(exc).__name__)
        raise HTTPException(503, str(exc) or "全市场账户级回测暂不可用") from None


@router.get("/picks")
def picks(day: date | None = None):
    if day and day > cutoff():
        raise HTTPException(422, "日期包含未收盘交易日")
    try:
        rec = sentiment_analyze(day)
        rd = rec.get("radar") or {}
        return {
            "date": rec["date"],
            "state": rec["state"],
            "adaptive_calibration": rec.get("adaptive_calibration"),
            "market_meta": rec.get("market_meta"),
            "themes": (rec.get("themes") or [])[:8],
            "limit_up_ladder": rd.get("limit_up_ladder"),
            "ladder_diagnosis": rd.get("ladder_diagnosis"),
            "exchange_monitors": rd.get("exchange_monitors"),
            "futures_macro": rd.get("futures_macro"),
            "hot_stocks": (rd.get("hot_stocks") or [])[:12],
            "ipo_calendar": rd.get("ipo_calendar"),
            "battle_anatomy": rec.get("battle_anatomy"),
            "playbook": rec.get("playbook"),
            "night_veto_review": rec.get("night_veto_review"),
        }
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Next-day picks unavailable: error=%s", type(exc).__name__)
        raise HTTPException(503, "次日选股与打板方案暂不可用") from None


@router.get("/live")
def live(refresh: bool = False):
    try:
        return live_pulse(refresh=refresh)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Live pulse radar failed: error=%s", type(exc).__name__)
        raise HTTPException(503, "盘中实时脉搏暂不可用") from None


@router.get("/alerts")
def alerts(limit: int = 15):
    return {"items": load_alerts(limit=max(1, min(limit, 50))), "account_brake": evaluate_account_brake()}


@router.get("/journal")
def get_journal():
    return evaluate_account_brake()


@router.post("/journal")
def add_journal_trade(req: JournalTradeEntry):
    return record_journal_trade(
        code=req.code,
        name=req.name,
        pnl_pct=req.pnl_pct,
        pnl_yuan=req.pnl_yuan,
        trade_date=req.trade_date,
        in_plan=req.in_plan,
        note=req.note,
    )


@router.post("/journal/import")
def import_journal_trades(req: JournalImportPayload):
    try:
        return import_broker_records(req.raw_text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.delete("/journal")
def reset_journal():
    return clear_journal()


@router.post("/holdings")
def holdings(req: HoldingsCheck):
    try:
        return diagnose_holdings([p.model_dump() for p in req.positions], sentiment_state=req.sentiment_state)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Holdings diagnostic failed: error=%s", type(exc).__name__)
        raise HTTPException(503, "无法诊断持仓日线或竞价数据，请核对代码与日期") from None


@router.get("/search")
def search(q: str = "", limit: int = 12):
    q_str = (q or "").strip()[:30]
    if not q_str:
        return {"items": []}
    return {"items": search_tickers(q_str, limit=max(1, min(limit, 25)))}


@router.get("/checkup/{code}")
def checkup(code: str, day: date | None = None):
    if len(code) != 6 or not code.isascii() or not code.isdigit():
        raise HTTPException(422, "请输入六位代码")
    if day and day > cutoff():
        raise HTTPException(422, "日期包含未收盘交易日")
    try:
        return stock_five_gate_checkup(code, day=day)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Stock 5-gate checkup unavailable: code=%s error=%s", code, type(exc).__name__)
        raise HTTPException(503, str(exc) or "单股短线五关体检暂不可用") from None


@router.get("/news/{code}")
def stock_news(code: str):
    if len(code) != 6 or not code.isascii() or not code.isdigit():
        raise HTTPException(422, "请输入六位代码")
    try:
        return timeline_news(code)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except (DataFetchError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Timeline news unavailable: code=%s error=%s", code, type(exc).__name__)
        raise HTTPException(503, "同花顺暂不可用，请检查密钥、网络和额度") from None


@router.get("/research/{code}")
def research(code: str):
    if len(code) != 6 or not code.isascii() or not code.isdigit():
        raise HTTPException(422, "请输入六位代码")
    try:
        end = cutoff()
        data = evidence(code, end)
        name = (data.get("fund") or {}).get("fund_name") or name_for(data["symbol"])
        return dict(**data, name=name, facts=build_facts(data), cutoff=end)
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Close research unavailable: code=%s error=%s", code, type(exc).__name__)
        raise HTTPException(
            503, "无法核实同花顺收盘数据，请检查代码、权限和网络后重试。"
        ) from None


@router.post("/replay")
def replay(req: Replay):
    entries, errors = registry()
    if req.strategy != "all" and req.strategy not in entries:
        raise HTTPException(422, "未找到策略")
    if req.strategy == "all" and req.params:
        raise HTTPException(422, "全部对比使用各策略默认参数")
    end = cutoff()
    if (req.end and req.end > end) or (req.start and req.start >= (req.end or end)):
        raise HTTPException(422, "区间无效或包含未收盘日期")
    try:
        codes = [req.code, *req.additional]
        if len(set(codes)) != len(codes):
            raise HTTPException(422, "组合内代码不能重复")
        with ThreadPoolExecutor(3) as pool:
            jobs = {code: pool.submit(history, code, end) for code in codes}
            series = {
                code: (close_market.adjust_bars(code, job.result()) if req.adjust else job.result())
                for code, job in jobs.items()
            }
        bars = series[req.code]
    except (DataFetchError, ValueError, TypeError, KeyError, OSError) as exc:
        LOG.warning("Close replay data unavailable: error=%s", type(exc).__name__)
        raise HTTPException(503, "历史数据不可用，请核对标的代码和同花顺服务") from None
    if req.start and req.start.isoformat() < bars[0]["date"]:
        raise HTTPException(422, "最早可选日期为 " + bars[0]["date"])
    results = []
    for k, entry in entries.items():
        if req.strategy not in ("all", k):
            continue
        try:
            opts = req.model_dump(
                include={
                    "capital",
                    "fee_bp",
                    "slip_bp",
                    "tax_bp",
                    "rush_slip_bp",
                    "stop_loss_pct",
                    "trail_pct",
                    "weak_open_pct",
                }
            )
            opts.update(
                overrides=req.params,
                start=str(req.start) if req.start else None,
                end=str(req.end) if req.end else None,
            )
            if req.additional:
                item = simulate_portfolio(series, entry, **opts)
            else:
                item = simulate(bars, req.code, entry, limit_pct=req.limit_pct, **opts)
            results.append(dict(key=k, **item))
        except ValueError as exc:
            errors.append(f"{entry.name}：{exc}")
        except Exception as exc:  # noqa: BLE001 - isolate broken local modules
            errors.append(f"{entry.name}：{type(exc).__name__}")
    if not results:
        raise HTTPException(422, "；".join(errors) or "没有可用策略")
    return {
        "items": results,
        "errors": errors,
        "settings": req.model_dump(),
        "source": "同花顺历史日线（前复权连续）" if req.adjust and close_market.FACTORS.exists() else "同花顺历史日线",
        "input_bars": {
            code: [r for r in rows if r["date"] <= results[0]["end"]]
            for code, rows in series.items()
        },
    }
