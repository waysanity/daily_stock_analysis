# -*- coding: utf-8 -*-
"""Weekly Taiwan breakout watchlist with forward paper tracking.

Research only: the rules failed their pre-registered 2014-2026 backtest, so the
output must never be read as a buy list. The rules are strict pass/fail gates,
unlike the factor-ranked ``pipeline.screen`` used for A-share / US, and thus
live in a separate module without touching that pipeline.

Every condition that cannot be evaluated is reported as unknown (``None``); it
never silently counts as a pass.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

TAIPEI = ZoneInfo("Asia/Taipei")
BENCHMARK = "0050.TW"
TAIEX = "^TWII"
ROUND_TRIP_COST = 0.007

_REVENUE_URLS = {
    ".TW": "https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
    ".TWO": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
}
_DISPOSAL_URLS = (
    "https://openapi.twse.com.tw/v1/announcement/punish",
    "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information",
)
_TDCC_URL = "https://opendata.tdcc.com.tw/getOD.ashx?id=1-5"
_YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
_HEADERS = {"User-Agent": "Mozilla/5.0"}
_OCF_TYPES = {"CashFlowsFromOperatingActivities", "NetCashInflowFromOperatingActivities"}
_BIG_HOLDER_LEVELS = {"12", "13", "14", "15"}  # holders of more than 400 lots


@dataclass(frozen=True)
class Rules:
    """Thresholds frozen before the backtest. Do not tune them on its results."""

    min_history: int = 250
    min_turnover: float = 2e7
    max_abs_return: float = 0.11
    min_revenue_yoy: float = 15.0
    max_gap_to_high: float = 0.08
    max_contraction: float = 0.6
    max_extension: float = 0.15
    trigger_volume_ratio: float = 1.2
    stop_atr: float = 2.0
    target_risk: float = 2.0
    time_stop_days: int = 20
    time_stop_risk: float = 0.5


RULES = Rules()


# --------------------------------------------------------------------------- data


def _get(
    url: str, *, params: Optional[dict] = None, timeout: float = 40, attempts: int = 3, as_json: bool = True
) -> Any:
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
            response.raise_for_status()
            # Exchange sites occasionally answer 200 with an HTML notice; retry that too.
            return response.json() if as_json else response.content
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            # Quota and permission errors will not heal within a retry window.
            if attempt == attempts or (400 <= status < 500 and status != 429):
                raise
        except requests.RequestException:
            if attempt == attempts:
                raise
        time.sleep(1.5 * attempt)
    raise RuntimeError("unreachable")


def _number(value: Any) -> Optional[float]:
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def fetch_revenue() -> dict[str, dict[str, Any]]:
    """Latest monthly revenue of every listed / OTC company, keyed by code."""
    out: dict[str, dict[str, Any]] = {}
    for suffix, url in _REVENUE_URLS.items():
        for row in _get(url):
            out[row["公司代號"].strip()] = {
                "name": row["公司名稱"].strip(),
                "industry": row["產業別"].strip(),
                "suffix": suffix,
                "month": str(int(row["資料年月"]) + 191100),
                "mom_yoy": _number(row["營業收入-去年同月增減(%)"]),
                "cum_yoy": _number(row["累計營業收入-前期比較增減(%)"]),
            }
    return out


def fetch_disposal_codes() -> set[str]:
    codes: set[str] = set()
    for url in _DISPOSAL_URLS:
        for row in _get(url):
            code = row.get("Code") or row.get("SecuritiesCompanyCode")
            if code:
                codes.add(str(code).strip())
    return codes


def fetch_bars(symbol: str, *, years: int = 2) -> Optional[pd.DataFrame]:
    payload = _get(_YAHOO_URL.format(symbol=symbol), params={"range": f"{years}y", "interval": "1d"})
    return parse_yahoo(payload)


def parse_yahoo(payload: dict) -> Optional[pd.DataFrame]:
    """Dividend/split-adjusted bars; the latest bar keeps its traded price."""
    result = payload["chart"]["result"][0]
    if not result.get("timestamp"):
        return None
    quote = result["indicators"]["quote"][0]
    frame = pd.DataFrame({k: quote[k] for k in ("open", "high", "low", "close", "volume")}, dtype=float)
    frame["adj"] = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], dtype=float)
    index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(TAIPEI)
    frame.index = index.tz_localize(None).normalize()
    frame = frame[~frame.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close", "adj"])
    # Yahoo repeats the previous price with zero volume on suspended days.
    frame = frame[(frame["close"] > 0) & (frame["volume"].fillna(0) > 0)]
    if frame.empty:
        return None
    frame["turnover"] = frame["close"] * frame["volume"]
    factor = frame.pop("adj") / frame["close"]
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column] * factor
    return frame


def _finmind(dataset: str, code: str, start: date) -> list[dict]:
    params = {"dataset": dataset, "data_id": code, "start_date": start.isoformat()}
    return _get(_FINMIND_URL, params=params)["data"]


def fetch_institutional(code: str, as_of: date) -> list[dict]:
    return _finmind("TaiwanStockInstitutionalInvestorsBuySell", code, as_of - timedelta(days=30))


def fetch_cash_flow(code: str, as_of: date) -> list[dict]:
    return _finmind("TaiwanStockCashFlowsStatement", code, as_of - timedelta(days=400))


def fetch_big_holders() -> tuple[str, dict[str, float]]:
    """Return (data date, share of custody held by >400-lot holders per code)."""
    return parse_tdcc(_get(_TDCC_URL, timeout=90, as_json=False).decode("utf-8-sig"))


def parse_tdcc(text: str) -> tuple[str, dict[str, float]]:
    share: dict[str, float] = {}
    day = ""
    rows = csv.reader(io.StringIO(text))
    next(rows, None)
    for row in rows:
        if len(row) >= 6 and row[2].strip() in _BIG_HOLDER_LEVELS:
            day = row[0].strip()
            code = row[1].strip()
            share[code] = round(share.get(code, 0.0) + float(row[5]), 2)
    if not share:
        raise ValueError("TDCC shareholding file has no rows")
    return day, share


# -------------------------------------------------------------------------- rules


def add_features(bars: pd.DataFrame, rules: Rules = RULES) -> pd.DataFrame:
    f = bars.copy()
    close, high, low, volume = f["close"], f["high"], f["low"], f["volume"]
    ma20, ma60, ma240 = (close.rolling(n).mean() for n in (20, 60, 240))
    previous = close.shift()
    true_range = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    f["ma20"] = ma20
    f["atr"] = true_range.rolling(14).mean()
    f["avg_turnover"] = f["turnover"].rolling(20).mean()
    f["gap_to_high"] = close / high.rolling(60).max() - 1
    f["extension"] = close / ma20 - 1
    recent = high.rolling(10).max() / low.rolling(10).min() - 1
    prior = (high.rolling(30).max() / low.rolling(30).min() - 1).shift(10)
    f["contraction"] = recent / prior
    # Daily moves beyond the 10% limit are data errors or capital changes.
    clean = close.pct_change().abs().rolling(60).max() <= rules.max_abs_return
    f["setup"] = (
        clean
        & (np.arange(len(f)) + 1 >= rules.min_history)
        & (f["avg_turnover"] >= rules.min_turnover)
        & (close > ma20)
        & (ma20 > ma60)
        & (close > ma240)
        & (f["gap_to_high"] >= -rules.max_gap_to_high)
        & (f["contraction"] <= rules.max_contraction)
        & (f["extension"] <= rules.max_extension)
    )
    f["trigger"] = (close > previous.rolling(19).max()) & (
        volume >= rules.trigger_volume_ratio * volume.shift().rolling(20).mean()
    )
    f["exit_low"] = low.shift().rolling(10).min()
    return f


def revenue_ok(row: dict[str, Any], rules: Rules = RULES) -> bool:
    values = (row["mom_yoy"], row["cum_yoy"])
    return all(v is not None and v >= rules.min_revenue_yoy for v in values)


def institutional_ok(rows: Iterable[dict], as_of: date) -> Optional[bool]:
    """Foreign + trust net buying over five sessions, and trust not net selling.

    Sessions come from the flow data itself because Yahoo sometimes drops a day.
    """
    rows = [row for row in rows if row["date"] <= as_of.isoformat()]
    sessions = sorted({row["date"] for row in rows})[-5:]
    if len(sessions) < 5 or sessions[-1] != as_of.isoformat():
        return None
    net = {"Foreign_Investor": 0.0, "Investment_Trust": 0.0}
    for row in rows:
        if row["date"] in sessions and row["name"] in net:
            net[row["name"]] += row["buy"] - row["sell"]
    return sum(net.values()) > 0 and net["Investment_Trust"] >= 0


def latest_cash_flow(rows: Iterable[dict]) -> tuple[Optional[str], Optional[float]]:
    """Latest reported quarter and its year-to-date operating cash flow."""
    values = {row["date"]: float(row["value"]) for row in rows if row["type"] in _OCF_TYPES}
    if not values:
        return None, None
    quarter = max(values)
    return quarter, values[quarter]


def big_holder_ok(current: dict[str, float], past: Optional[dict[str, float]], code: str) -> Optional[bool]:
    if not past or code not in current or code not in past:
        return None
    return current[code] > past[code]


# ------------------------------------------------------------------ paper tracking


def simulate(bars: pd.DataFrame, as_of: date, rules: Rules = RULES) -> dict[str, Any]:
    """Follow one watchlist entry forward with the rules used in the backtest.

    The entry must trigger during the first trading week after ``as_of``. Fills
    are conservative: a stop is assumed to be hit before a target on the same
    bar, gaps fill at the open and locked-limit sessions cannot trade.
    """
    f = add_features(bars, rules)
    days = f.index
    o, h, lo, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    after = np.flatnonzero(days > pd.Timestamp(as_of))
    if not len(after):
        return {"status": "waiting"}
    week = days[after[0]].to_period("W-SUN")
    signal = None
    for i in after:
        if days[i].to_period("W-SUN") != week:
            return {"status": "expired"}
        if c[i] < f["ma20"].iat[i]:
            return {"status": "invalidated", "date": _iso(days[i])}
        if f["trigger"].iat[i]:
            signal = i
            break
    if signal is None:
        return {"status": "waiting"}
    entry = signal + 1
    if entry >= len(c):
        return {"status": "triggered", "date": _iso(days[signal])}
    atr = f["atr"].iat[signal]
    if o[entry] > c[signal] + atr:
        return {"status": "skipped_gap", "date": _iso(days[entry])}
    if h[entry] == lo[entry] and o[entry] > c[signal]:
        return {"status": "skipped_locked", "date": _iso(days[entry])}

    price, risk = o[entry], rules.stop_atr * atr
    stop, target = price - risk, price + rules.target_risk * risk
    banked, remaining, exit_next = 0.0, 1.0, False
    result = {"entry_date": _iso(days[entry]), "entry": price, "stop": stop}

    def close_at(i: int, fill: float) -> dict[str, Any]:
        gross = banked + remaining * (fill - price)
        return {
            **result,
            "status": "closed",
            "exit_date": _iso(days[i]),
            "return": gross / price - ROUND_TRIP_COST,
            "r": (gross - ROUND_TRIP_COST * price) / risk,
        }

    for i in range(entry, len(c)):
        if i > entry and h[i] == lo[i] and c[i] < c[i - 1]:
            exit_next = exit_next or lo[i] <= stop
            continue
        if exit_next:
            return close_at(i, o[i])
        if lo[i] <= stop:
            return close_at(i, min(o[i], stop) if i > entry else stop)
        if remaining == 1.0 and h[i] >= target:
            banked = 0.5 * ((max(o[i], target) if i > entry else target) - price)
            remaining = 0.5
        held = i - entry + 1
        stalled = held == rules.time_stop_days and c[i] - price < rules.time_stop_risk * risk
        exit_next = c[i] < f["exit_low"].iat[i] or stalled
    open_result = close_at(len(c) - 1, c[-1])
    return {**open_result, "status": "open"}


def _iso(day: pd.Timestamp) -> str:
    return day.date().isoformat()


def track(lists: list[dict], load: Callable[[str], Optional[pd.DataFrame]], benchmark: pd.DataFrame) -> list[dict]:
    """Recompute every past watchlist entry from prices; no fills are stored.

    A stock already held in a group is not entered again, matching the backtest.
    """
    trades: list[dict] = []
    busy_until: dict[tuple[str, str], str] = {}
    for watchlist in sorted(lists, key=lambda item: item["as_of"]):
        for item in watchlist["items"]:
            bars = load(item["symbol"])
            if bars is None:
                continue
            outcome = simulate(bars, date.fromisoformat(watchlist["as_of"]))
            entry_date = outcome.get("entry_date")
            for group in ("core", "full"):
                if group == "full" and not item["full_pass"]:
                    continue
                key = (group, item["symbol"])
                if entry_date and entry_date <= busy_until.get(key, ""):
                    continue
                if entry_date:
                    busy_until[key] = "9999" if outcome["status"] == "open" else outcome["exit_date"]
                trade = {"group": group, "symbol": item["symbol"], "name": item["name"], "list": watchlist["as_of"]}
                trade.update(outcome)
                if entry_date:
                    start = benchmark["open"].asof(pd.Timestamp(entry_date))
                    end = benchmark["close"].asof(pd.Timestamp(outcome["exit_date"]))
                    trade["benchmark"] = end / start - 1
                trades.append(trade)
    return trades


# ---------------------------------------------------------------------- weekly run


def last_completed_week_end(now: datetime) -> date:
    """The latest Friday whose trading week is over (Saturday onwards)."""
    today = now.astimezone(TAIPEI).date()
    return today - timedelta(days=(today.weekday() - 4) % 7 or (7 if today.weekday() == 4 else 0))


def _load_many(symbols: Iterable[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    failed: list[str] = []

    def one(symbol: str) -> Optional[pd.DataFrame]:
        try:
            return fetch_bars(symbol)
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            logger.warning("Taiwan weekly screen: price fetch failed for %s: %s", symbol, type(exc).__name__)
            failed.append(symbol)
            return None

    symbols = list(symbols)
    with ThreadPoolExecutor(8) as pool:
        frames = dict(zip(symbols, pool.map(one, symbols)))
    return {k: v for k, v in frames.items() if v is not None}, sorted(failed)


def _optional(label: str, notes: list[str], call: Callable[[], Any], default: Any) -> Any:
    """Run a non-essential source; a failure leaves the condition unknown."""
    try:
        return call()
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("Taiwan weekly screen: %s unavailable: %s", label, type(exc).__name__)
        notes.append(label)
        return default


def _past_holders(state: Path, day: str) -> Optional[dict[str, float]]:
    """Snapshot closest to four weeks before ``day`` (accepts 25 to 35 days)."""
    current = datetime.strptime(day, "%Y%m%d")
    options = []
    for path in (state / "holders").glob("*.json"):
        age = (current - datetime.strptime(path.stem, "%Y%m%d")).days
        if 25 <= age <= 35:
            options.append((abs(age - 28), path))
    return json.loads(min(options)[1].read_text(encoding="utf-8")) if options else None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def run_weekly(state: Path, now: Optional[datetime] = None) -> tuple[dict, str]:
    """Build this week's list, refresh paper results, and persist both in ``state``."""
    week_end = last_completed_week_end(now or datetime.now(TAIPEI))
    revenue = fetch_revenue()
    growing = [code for code, row in revenue.items() if revenue_ok(row)]
    notes: list[str] = []
    disposal = _optional("disposal", notes, fetch_disposal_codes, set())
    indices, index_failed = _load_many([BENCHMARK, TAIEX])
    if index_failed or len(indices) < 2:
        raise RuntimeError("Benchmark prices are unavailable; the weekly list was not produced")
    # Use both series: Yahoo can miss the latest session of either one.
    as_of = max(day.date() for frame in indices.values() for day in frame.index if day.date() <= week_end)

    frames, failed = _load_many(code + revenue[code]["suffix"] for code in growing)
    if len(failed) > 0.05 * max(len(growing), 1):
        raise RuntimeError(f"Price fetch failed for {len(failed)} of {len(growing)} stocks; list not produced")

    holder_day, holders = _optional("holders", notes, fetch_big_holders, ("", {}))
    past = None
    if holder_day:
        _write_json(state / "holders" / f"{holder_day}.json", holders)
        past = _past_holders(state, holder_day)

    items = []
    for code in growing:
        row = revenue[code]
        symbol = code + row["suffix"]
        bars = frames.get(symbol)
        if bars is None or code in disposal:
            continue
        bars = bars[bars.index <= pd.Timestamp(as_of)]
        if bars.empty or bars.index[-1].date() != as_of:
            continue
        f = add_features(bars)
        last = f.iloc[-1]
        if not last["setup"]:
            continue
        flows = _optional(f"institutional {code}", notes, lambda: fetch_institutional(code, as_of), [])
        cash_rows = _optional(f"cash_flow {code}", notes, lambda: fetch_cash_flow(code, as_of), [])
        quarter, cash = latest_cash_flow(cash_rows)
        checks = {
            "institutional": institutional_ok(flows, as_of),
            "cash_flow": None if cash is None else cash > 0,
            "big_holders": big_holder_ok(holders, past, code),
        }
        trigger = float(f["close"].iloc[-19:].max())
        items.append({
            "code": code, "symbol": symbol, "name": row["name"], "industry": row["industry"],
            "close": float(last["close"]), "mom_yoy": row["mom_yoy"], "cum_yoy": row["cum_yoy"],
            "revenue_month": row["month"], "trigger_close": trigger,
            "trigger_volume": float(RULES.trigger_volume_ratio * f["volume"].iloc[-20:].mean()),
            "stop_distance": float(RULES.stop_atr * last["atr"]),
            "avg_turnover": float(last["avg_turnover"]), "contraction": float(last["contraction"]),
            "cash_flow": cash, "cash_flow_quarter": quarter, "big_holder_pct": holders.get(code),
            "checks": checks,
            # Big-holder history starts empty, so unknown there does not block the full group.
            "full_pass": checks["institutional"] is True and checks["cash_flow"] is True
            and checks["big_holders"] is not False,
        })
    items.sort(key=lambda item: (not item["full_pass"], item["contraction"]))

    index_close = indices[TAIEX]["close"]
    index_close = index_close[index_close.index <= pd.Timestamp(as_of)]
    watchlist = {
        "as_of": as_of.isoformat(),
        "generated_at": (now or datetime.now(TAIPEI)).isoformat(timespec="seconds"),
        "market_strong": bool(index_close.iloc[-1] > max(index_close.iloc[-20:].mean(), index_close.iloc[-60:].mean())),
        "universe": len(revenue), "revenue_pass": len(growing), "price_failed": failed,
        "unavailable": notes, "items": items,
    }
    path = state / "lists" / f"{as_of.isoformat()}.json"
    if path.exists():
        # The first list of a week is the forward record; later runs must not rewrite it.
        watchlist = json.loads(path.read_text(encoding="utf-8"))
        logger.info("Taiwan weekly screen: keeping existing list for %s", as_of)
    else:
        _write_json(path, watchlist)

    lists = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((state / "lists").glob("*.json"))]
    tracked = {item["symbol"] for entry in lists for item in entry["items"]}
    history, missing = _load_many(tracked)
    trades = track(lists, history.get, indices[BENCHMARK])
    _write_json(state / "paper.json", {"updated": as_of.isoformat(), "missing_prices": missing, "trades": trades})
    report = render(watchlist, trades, missing)
    (state / "report.md").write_text(report, encoding="utf-8")
    return watchlist, report


# ------------------------------------------------------------------------- report

_MARK = {True: "符合", False: "不符合", None: "未驗證"}
_STATUS = {
    "waiting": "等待觸發", "triggered": "已觸發，待下一交易日開盤", "expired": "一週內未觸發",
    "invalidated": "跌破月線，失效", "skipped_gap": "跳空過高，放棄", "skipped_locked": "鎖漲停，買不到",
    "open": "持有中", "closed": "已出場",
}


def render(watchlist: dict, trades: list[dict], missing: list[str]) -> str:
    items = watchlist["items"]
    full = sum(item["full_pass"] for item in items)
    lines = [
        f"# 台股每週研究名單（{watchlist['as_of']}）", "",
        f"共 {len(items)} 檔符合營收與型態條件，其中 {full} 檔也符合法人與現金流條件。"
        f"大盤{'站上' if watchlist['market_strong'] else '未站上'}月線與季線。", "",
        "僅供研究與紙上追蹤。這套規則在 2014–2026 年回測未通過，不能用來下單。", "",
    ]
    if items:
        lines += [
            "| 股票 | 產業 | 收盤 | 觸發價（收盤高於） | 觸發量（張） | 停損距離 | 單月／累計營收年增 | 法人 | 現金流 | 大戶 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for item in items:
            checks = item["checks"]
            lines.append(
                f"| {item['name']} {item['code']} | {item['industry']} | {item['close']:.2f} | "
                f"{item['trigger_close']:.2f} | {item['trigger_volume'] / 1000:,.0f} | {item['stop_distance']:.2f} | "
                f"{item['mom_yoy']:+.0f}%／{item['cum_yoy']:+.0f}% | {_MARK[checks['institutional']]} | "
                f"{_MARK[checks['cash_flow']]} | {_MARK[checks['big_holders']]} |"
            )
        lines += ["", "觸發價、量與停損距離以名單日資料估算，觸發當天要重算。大戶條件需累積四週資料。", ""]
    lines += ["## 紙上績效", ""]
    for group, label in (("core", "營收與型態"), ("full", "再加法人與現金流")):
        rows = [t for t in trades if t["group"] == group]
        closed = [t for t in rows if t["status"] == "closed"]
        summary = f"- **{label}：** 追蹤 {len(rows)} 筆，持有中 {sum(t['status'] == 'open' for t in rows)} 筆，已出場 {len(closed)} 筆"
        if closed:
            mean_r = np.mean([t["r"] for t in closed])
            excess = np.mean([t["return"] - t["benchmark"] for t in closed])
            wins = np.mean([t["return"] > 0 for t in closed])
            summary += f"，勝率 {wins:.0%}，每冒 1 元風險平均 {mean_r:+.2f} 元，相對 0050 {excess:+.1%}"
        lines.append(summary + "。")
    active = [t for t in trades if t["group"] == "core" and t["status"] in ("triggered", "open", "closed")]
    if active:
        lines += ["", "| 股票 | 名單日 | 狀態 | 進場日 | 進場價 | 扣成本報酬 |", "| --- | --- | --- | --- | --- | --- |"]
        for t in active:
            entry = f"{t['entry']:.2f}" if "entry" in t else "—"
            result = f"{t['return']:+.1%}" if "return" in t else "—"
            lines.append(
                f"| {t['name']} {t['symbol']} | {t['list']} | {_STATUS[t['status']]} | {t.get('entry_date', '—')} | {entry} | {result} |"
            )
    if watchlist["unavailable"] or watchlist["price_failed"] or missing:
        lines += ["", "## 資料缺口", ""]
        if watchlist["unavailable"]:
            lines.append("- 未取得的來源：" + "、".join(watchlist["unavailable"]))
        if watchlist["price_failed"] or missing:
            lines.append("- 未取得股價：" + "、".join(sorted({*watchlist["price_failed"], *missing})))
    return "\n".join(lines) + "\n"
