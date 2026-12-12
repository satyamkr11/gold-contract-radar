"""Deterministic execution fixtures, never market performance evidence."""
from datetime import date, timedelta

import pandas as pd
import pytest

from src.backtest import WalkForwardBacktester
from src.filters import CostModel
from src.normalization import add_normalized_columns, denormalize_price


def bars():
    base = date(2026, 9, 1)
    expiry = date(2026, 10, 30)
    rows = []
    for day, (spread, opened) in enumerate(zip([0, 2, 8, 1, 1], [0, 2, 8, 6, 1])):
        for symbol in ("GOLDGUINEA", "GOLDPETAL"):
            a = symbol == "GOLDGUINEA"
            open_quote = denormalize_price(100 + (opened if a else 0), symbol)
            close_quote = denormalize_price(100 + (spread if a else 0), symbol)
            rows.append(dict(trade_date=base+timedelta(days=day), symbol=symbol, expiry_date=expiry,
                             open=open_quote, low=min(open_quote, close_quote),
                             high=max(open_quote, close_quote), close=close_quote,
                             volume_lots=30, open_interest_lots=100, value_lacs=10))
    return pd.DataFrame(rows)


def engine():
    return WalkForwardBacktester(min_lookback_days=3, z_window=2, slippage_bps=0)


def test_signal_timing_and_open_only_pnl():
    report = engine().run(bars().sample(frac=1, random_state=42))
    assert report.total_trades == 1
    trade = report.trades[0]
    assert (trade["signal_date"], trade["entry_date"], trade["exit_date"]) == (
        "2026-09-03", "2026-09-04", "2026-09-05")
    assert trade["gross_pnl_inr"] == pytest.approx(500)
    assert report.gross_profit_factor is None
    assert report.total_net_pnl_inr == pytest.approx(500 - report.total_costs_inr)


def test_liquidity_filters_both_legs_using_only_signal_day_information():
    data = bars()
    day = date(2026, 9, 3)
    leg_b = data.symbol == "GOLDPETAL"
    data.loc[leg_b & (data.trade_date == day+timedelta(days=1)), "volume_lots"] = 0
    assert engine().run(data).total_trades == 1
    data.loc[leg_b & (data.trade_date == day), "volume_lots"] = 0
    report = engine().run(data)
    assert (report.total_trades, report.unclosed_positions) == (0, 0)


def test_invalid_next_open_cancels_entry_and_missing_exit_is_not_fabricated():
    data = bars()
    leg_b = data.symbol == "GOLDPETAL"
    data.loc[leg_b & (data.trade_date == date(2026, 9, 4)), "open"] = 0
    report = engine().run(data)
    assert (report.total_trades, report.unclosed_positions) == (0, 0)
    data = bars()
    data = data.loc[~(leg_b & (data.trade_date == date(2026, 9, 5)))]
    report = engine().run(data)
    assert (report.total_trades, report.unclosed_positions) == (0, 1)


def test_no_entry_inside_calendar_expiry_guard():
    data = bars()
    data["expiry_date"] = date(2026, 9, 6)
    report = engine().run(data)
    assert (report.total_trades, report.unclosed_positions) == (0, 0)


def test_actual_buy_and_sell_turnover_are_modeled_separately():
    cost = CostModel(default_slippage_bps=3).calculate_round_trip_cost(120_000, sell_notional=180_000)
    assert cost["ctt_inr"] == pytest.approx(18)
    assert cost["stamp_duty_inr"] == pytest.approx(2.4)
    assert cost["slippage_inr"] == pytest.approx(90)


def test_vector_normalization_excludes_invalid_ohlc():
    data = bars().iloc[:1].copy()
    data["open"] = float("inf")
    data["close"] = 0
    row = add_normalized_columns(data).iloc[0]
    assert pd.isna(row.norm_open) and pd.isna(row.norm_close)



def test_exit_at_first_open_inside_expiry_buffer():
    data = bars()
    data["expiry_date"] = date(2026, 9, 7)
    report = engine().run(data)
    assert report.total_trades == 1
    assert report.trades[0]["exit_date"] == "2026-09-05"
    assert report.trades[0]["exit_reason"] == "EXPIRY_BUFFER"


def test_no_executable_signal_if_each_pair_has_insufficient_dispersion():
    data = bars()
    data.loc[data.symbol == "GOLDGUINEA", "close"] = denormalize_price(101, "GOLDGUINEA")
    report = engine().run(data)
    assert not report.is_sufficient_data
    assert "nonzero dispersion" in report.status_message


def test_missing_signal_day_liquidity_blocks_entry():
    data = bars()
    data["value_lacs"] = data["value_lacs"].astype(float)
    data.loc[(data.symbol == "GOLDGUINEA") & (data.trade_date == date(2026, 9, 3)), "value_lacs"] = float("nan")
    report = engine().run(data)
    assert (report.total_trades, report.unclosed_positions) == (0, 0)
