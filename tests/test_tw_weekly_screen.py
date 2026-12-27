# -*- coding: utf-8 -*-
"""Offline tests for the Taiwan weekly research list and its paper tracking."""

import json
import os
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services import tw_weekly_screening as tw  # noqa: E402

AS_OF = date(2026, 12, 18)  # a Friday


def make_bars(after=(), end=AS_OF, sessions=300):
    """A steady uptrend that tightens before ``end``, then explicit OHLCV bars."""
    index = pd.bdate_range(end=end, periods=sessions)
    close = np.linspace(50, 100, sessions)
    spread = np.full(sessions, 0.02)
    spread[-10:] = 0.004
    frame = pd.DataFrame(
        {"open": close, "high": close * (1 + spread), "low": close * (1 - spread), "close": close, "volume": 1e6},
        index=index,
    )
    if after:
        extra = pd.DataFrame(
            after, columns=["open", "high", "low", "close", "volume"], dtype=float,
            index=pd.bdate_range(start=pd.Timestamp(end) + pd.Timedelta(days=1), periods=len(after)),
        )
        frame = pd.concat([frame, extra])
    frame["turnover"] = frame["close"] * frame["volume"]
    return frame


TRIGGER = (101, 103, 100.5, 102, 2e6)


def test_setup_accepts_tight_uptrend_and_rejects_each_broken_gate():
    assert tw.add_features(make_bars())["setup"].iloc[-1]
    assert not tw.add_features(make_bars(sessions=249))["setup"].iloc[-1]
    thin = make_bars()
    thin["turnover"] /= 10
    assert not tw.add_features(thin)["setup"].iloc[-1]
    glitch = make_bars()
    glitch.iloc[-30, glitch.columns.get_loc("close")] *= 1.3
    assert not tw.add_features(glitch)["setup"].iloc[-1]


@pytest.mark.parametrize("mom,cum,expected", [(15, 15, True), (14.9, 30, False), (30, None, False)])
def test_revenue_gate(mom, cum, expected):
    assert tw.revenue_ok({"mom_yoy": mom, "cum_yoy": cum}) is expected


def flows(foreign, trust):
    days = [d.date().isoformat() for d in pd.bdate_range(end=AS_OF, periods=6)]
    return [
        {"date": day, "name": name, "buy": value, "sell": 0}
        for day, f, t in zip(days, foreign, trust)
        for name, value in (("Foreign_Investor", f), ("Investment_Trust", t), ("Dealer_self", -9999))
    ]


def test_institutional_uses_last_five_sessions_and_reports_unknown():
    # The oldest of six sessions is outside the window.
    assert tw.institutional_ok(flows([-999, 1, 1, 1, 1, 1], [0] * 6), AS_OF) is True
    assert tw.institutional_ok(flows([9] * 6, [0, 0, 0, 0, 0, -1]), AS_OF) is False
    assert tw.institutional_ok(flows([-9] * 6, [1] * 6), AS_OF) is False
    assert tw.institutional_ok([], AS_OF) is None
    assert tw.institutional_ok(flows([1] * 6, [0] * 6), date(2026, 12, 21)) is None


def test_cash_flow_and_holders_unknown_is_not_a_pass():
    rows = [
        {"date": "2026-06-30", "type": "CashFlowsFromOperatingActivities", "value": 5},
        {"date": "2026-09-30", "type": "CashFlowsFromOperatingActivities", "value": -7},
        {"date": "2026-12-31", "type": "Depreciation", "value": 1},
    ]
    assert tw.latest_cash_flow(rows) == ("2026-09-30", -7)
    assert tw.latest_cash_flow([]) == (None, None)
    assert tw.big_holder_ok({"1": 50.0}, None, "1") is None
    assert tw.big_holder_ok({"1": 50.0}, {"1": 49.0}, "1") is True
    assert tw.big_holder_ok({"1": 50.0}, {"1": 50.0}, "1") is False


def test_parse_tdcc_sums_only_large_holder_levels():
    text = "資料日期,證券代號,持股分級,人數,股數,占集保庫存數比例%\n" + "".join(
        f"20261218,2330  ,{level},1,1,{pct}\n" for level, pct in ((11, 9), (12, 1.5), (15, 60), (16, 0), (17, 100))
    )
    assert tw.parse_tdcc(text) == ("20261218", {"2330": 61.5})
    with pytest.raises(ValueError):
        tw.parse_tdcc("header\n")


def test_parse_yahoo_adjusts_history_but_keeps_latest_price():
    stamps = [int(pd.Timestamp(d, tz="Asia/Taipei").timestamp()) for d in ("2026-12-16", "2026-12-17", "2026-12-18")]
    quote = {k: [100.0, 100.0, 50.0] for k in ("open", "high", "low", "close")}
    quote["volume"] = [10, 0, 10]
    payload = {"chart": {"result": [{
        "timestamp": stamps, "indicators": {"quote": [quote], "adjclose": [{"adjclose": [50.0, 50.0, 50.0]}]},
    }]}}
    bars = tw.parse_yahoo(payload)
    assert list(bars["close"]) == [50.0, 50.0]  # the zero-volume session is dropped
    assert bars["turnover"].iloc[0] == 1000


@pytest.mark.parametrize("after,status", [
    ([], "waiting"),
    ([(100, 100.4, 99.8, 100.1, 1e6)], "waiting"),
    ([(100, 100.4, 99.8, 100.1, 1e6)] * 6, "expired"),
    ([(96, 97, 90, 91, 3e6)], "invalidated"),
    ([TRIGGER], "triggered"),
    ([TRIGGER, (112, 113, 111, 112, 2e6)], "skipped_gap"),
    ([TRIGGER, (103, 103, 103, 103, 2e6)], "skipped_locked"),
    ([TRIGGER, (102, 103, 101.5, 102.5, 1e6)], "open"),
])
def test_simulate_entry_states(after, status):
    assert tw.simulate(make_bars(after), AS_OF)["status"] == status


def test_simulate_stop_loses_one_risk_plus_cost_and_gap_loses_more():
    stopped = tw.simulate(make_bars([TRIGGER, (102, 103, 101.5, 102.5, 1e6), (101, 101, 80, 85, 1e6)]), AS_OF)
    risk = stopped["entry"] - stopped["stop"]
    assert stopped["status"] == "closed"
    assert stopped["r"] == pytest.approx(-1 - tw.ROUND_TRIP_COST * stopped["entry"] / risk)
    gapped = tw.simulate(make_bars([TRIGGER, (102, 103, 101.5, 102.5, 1e6), (85, 86, 80, 85, 1e6)]), AS_OF)
    assert gapped["r"] < stopped["r"]


def test_simulate_stop_wins_when_target_is_hit_on_the_same_bar():
    result = tw.simulate(make_bars([TRIGGER, (102, 130, 80, 110, 1e6)]), AS_OF)
    assert result["status"] == "closed" and result["r"] < -1


def test_simulate_half_target_then_exits_next_open_after_ten_day_low():
    after = [TRIGGER, (102, 125, 101.5, 124, 1e6), (124, 125, 101, 101, 1e6), (105, 106, 104, 105, 1e6)]
    result = tw.simulate(make_bars(after), AS_OF)
    assert result["status"] in ("open", "closed") and result["r"] > 0


def test_simulate_time_stop_sells_at_next_open():
    flat = [(102, 102.6, 101.8, 102.1, 1e6)] * 21
    result = tw.simulate(make_bars([TRIGGER, *flat]), AS_OF)
    held = np.busday_count(result["entry_date"], result["exit_date"])
    assert result["status"] == "closed" and held == 20


def watch(day, full=True):
    return {"as_of": day, "items": [{"symbol": "1.TW", "name": "甲", "full_pass": full}]}


def test_track_separates_groups_and_does_not_reenter_an_open_position():
    # A second list one week later triggers again while the first trade is open.
    after = [TRIGGER, *[(102 + i, 103 + i, 101.5 + i, 102.8 + i, 3e6) for i in range(7)]]
    bars = make_bars(after)
    benchmark = make_bars([(100, 100, 100, 100, 1)] * 8)
    trades = tw.track([watch("2026-12-25"), watch("2026-12-18", full=False)], {"1.TW": bars}.get, benchmark)
    entered = [(t["group"], t["list"]) for t in trades if "entry_date" in t]
    assert entered == [("core", "2026-12-18"), ("full", "2026-12-25")]
    assert all("benchmark" in t for t in trades if "entry_date" in t)


@pytest.mark.parametrize("now,expected", [
    ("2026-12-18T20:00", date(2026, 12, 11)),  # Friday evening: this week is not final yet
    ("2026-12-19T09:00", date(2026, 12, 18)),
    ("2026-12-21T09:00", date(2026, 12, 18)),
])
def test_last_completed_week_end(now, expected):
    assert tw.last_completed_week_end(datetime.fromisoformat(now).replace(tzinfo=tw.TAIPEI)) == expected


@pytest.fixture
def sources(monkeypatch):
    revenue = {
        code: {"name": name, "industry": "測試", "suffix": ".TW", "month": "202611", "mom_yoy": yoy, "cum_yoy": yoy}
        for code, name, yoy in (("1111", "甲", 30.0), ("2222", "乙", 5.0), ("3333", "丙", 30.0))
    }
    monkeypatch.setattr(tw, "fetch_revenue", lambda: revenue)
    monkeypatch.setattr(tw, "fetch_disposal_codes", lambda: {"3333"})
    monkeypatch.setattr(tw, "fetch_bars", lambda symbol: make_bars())
    monkeypatch.setattr(tw, "fetch_big_holders", lambda: ("20261218", {"1111": 60.0}))
    monkeypatch.setattr(tw, "fetch_institutional", lambda code, day: flows([1] * 6, [0] * 6))
    monkeypatch.setattr(tw, "fetch_cash_flow", lambda code, day: [
        {"date": "2026-09-30", "type": "CashFlowsFromOperatingActivities", "value": 1}])
    return monkeypatch


NOW = datetime(2026, 12, 20, 9, tzinfo=tw.TAIPEI)


def test_run_weekly_writes_list_and_never_rewrites_it(sources, tmp_path):
    result, report = tw.run_weekly(tmp_path, NOW)
    assert [item["code"] for item in result["items"]] == ["1111"]
    assert result["items"][0]["full_pass"] and result["items"][0]["checks"]["big_holders"] is None
    assert "不能用來下單" in report and "甲 1111" in report
    sources.setattr(tw, "fetch_disposal_codes", lambda: {"1111", "3333"})
    again, _ = tw.run_weekly(tmp_path, NOW)
    assert again == result
    assert json.loads((tmp_path / "paper.json").read_text(encoding="utf-8"))["trades"]


def test_run_weekly_uses_four_week_old_holder_snapshot(sources, tmp_path):
    tw._write_json(tmp_path / "holders" / "20261120.json", {"1111": 61.0})
    result, _ = tw.run_weekly(tmp_path, NOW)
    item = result["items"][0]
    assert item["checks"]["big_holders"] is False and not item["full_pass"]


def test_run_weekly_marks_failed_source_unknown(sources, tmp_path):
    def down(code, day):
        raise requests.ConnectionError("down")

    sources.setattr(tw, "fetch_cash_flow", down)
    result, report = tw.run_weekly(tmp_path, NOW)
    item = result["items"][0]
    assert item["checks"]["cash_flow"] is None and not item["full_pass"]
    assert "cash_flow 1111" in report


def test_run_weekly_refuses_partial_prices(sources, tmp_path):
    def bars(symbol):
        if symbol == "1111.TW":
            raise requests.ConnectionError("down")
        return make_bars()

    sources.setattr(tw, "fetch_bars", bars)
    with pytest.raises(RuntimeError):
        tw.run_weekly(tmp_path, NOW)
    assert not (tmp_path / "lists").exists()
