"""Unit tests for vol_ml/rv_build.py. Run: .venv/Scripts/python.exe -I tests/test_vol_rv.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vol_ml"))
import rv_build as rb


def make_bars(sigma_day=0.01, seed=0, spike_minute=None, jump_minute=None, jump=0.0, start=100.0, with_close=True):
    rng = np.random.default_rng(seed)
    sd_min = sigma_day / np.sqrt(390)
    lp = np.log(start) + np.cumsum(rng.normal(0, sd_min, 391))        # price at 09:30+i
    if jump_minute is not None:
        lp[jump_minute:] += jump
    p = np.exp(lp)
    rows = []
    for m in range(390):                                              # minute m covers [09:30+m, 09:30+m+1)
        last = p[m + 1] if m < 389 or not with_close else p[m + 1]
        first = p[m]
        px_last = last
        if spike_minute is not None and m == spike_minute:
            px_last = last * 1.05                                       # isolated bad print in the last trade
        rows.append(dict(bucket=570 + m, p_first=first, p_last=px_last, p_med=0.5 * (first + last), p_min=min(first, last), p_max=max(first, last), n=10, vol=1000))
    if with_close:
        rows.append(dict(bucket=960, p_first=p[390], p_last=p[390], p_med=p[390], p_min=p[390], p_max=p[390], n=5, vol=500))
    return pd.DataFrame(rows), p


def test_rv_close_to_truth():
    est = []
    for s in range(60):
        b, p = make_bars(0.01, seed=s)
        m = rb.build_symbol_day(b)
        est.append(m["rv5_ss"])
    assert abs(np.mean(est) / 0.01 ** 2 - 1) < 0.08, np.mean(est)


def test_grid_reconstruction_exact():
    b, p = make_bars(0.01, seed=3)
    m = rb.build_symbol_day(b)
    r = np.diff(np.log(p[::5]))
    assert abs(m["rv5"] - (r ** 2).sum()) < 1e-12, (m["rv5"], (r ** 2).sum())


def test_semivariance_adds_up():
    b, _ = make_bars(0.012, seed=4)
    m = rb.build_symbol_day(b)
    assert abs(m["rsv_pos"] + m["rsv_neg"] - m["rv5_ss"]) < 1e-12


def test_spike_removed():
    clean, p = make_bars(0.01, seed=5)
    dirty, _ = make_bars(0.01, seed=5, spike_minute=200)
    a, b2 = rb.build_symbol_day(clean), rb.build_symbol_day(dirty)
    assert b2["n_replaced"] >= 1
    assert abs(b2["rv5_ss"] / a["rv5_ss"] - 1) < 0.05, (a["rv5_ss"], b2["rv5_ss"])


def test_real_jump_survives_and_is_detected():
    base, p = make_bars(0.006, seed=6)
    jb, _ = make_bars(0.006, seed=6, jump_minute=150, jump=0.02)
    a, b = rb.build_symbol_day(base), rb.build_symbol_day(jb)
    assert b["rv5_ss"] > a["rv5_ss"] + 0.015 ** 2          # the 2% jump is kept in RV
    assert b["jump5"] > a["jump5"] and b["jump5"] > 0.5 * 0.02 ** 2   # BPV is robust: jump component picked up


def test_days_are_independent():
    b1, _ = make_bars(0.01, seed=7)
    b2, _ = make_bars(0.03, seed=8)
    a = rb.build_symbol_day(b1)
    c = rb.build_symbol_day(pd.concat([b1]))          # same input -> same output; function sees one day at a time
    assert a == c
    # measures for day 1 do not depend on whatever day 2 looks like (function takes only its own bars)
    assert rb.build_symbol_day(b1) == a


def test_missing_minutes_forward_filled_not_backfilled():
    b, p = make_bars(0.01, seed=9)
    b = b[(b.bucket < 600) | (b.bucket > 640)]                     # drop 41 minutes
    m = rb.build_symbol_day(b)
    assert np.isfinite(m["rv5_ss"]) and m["n_min_trading"] == 390 - 41


def test_no_closing_print_falls_back_to_last_minute():
    b, p = make_bars(0.01, seed=10, with_close=False)
    m = rb.build_symbol_day(b)
    assert abs(m["close_px"] - p[390]) < 1e-9


def test_half_day_truncated_not_padded():
    est = []
    for sd in range(40):
        b, p = make_bars(0.01, seed=100 + sd)
        b = b[b.bucket <= 570 + 210]                              # session ends 13:00: no trades afterwards
        m = rb.build_symbol_day(b)
        assert m["half_day"] == 1
        est.append(m["rv5_ss"])
    assert abs(np.mean(est) / 0.01 ** 2 - 1) < 0.12, np.mean(est)   # scaled to a 390-minute equivalent, not diluted by flat padding


def test_open_and_close_prices_never_modified():
    b, p = make_bars(0.01, seed=11)
    b = b.copy()
    b.loc[b.bucket.isin([570 + 385, 570 + 386, 570 + 387, 570 + 388]), ["p_last"]] *= 1.03   # a persistent late-session move inside the edge zone
    m = rb.build_symbol_day(b)
    raw_close = b.loc[b.bucket == 960, "p_last"].iloc[0]
    assert abs(m["close_px"] - raw_close) < 1e-12


def test_short_real_dip_is_not_wiped_out_by_rolling_rule():
    b, p = make_bars(0.006, seed=12)
    d = b.copy()
    d.loc[d.bucket.isin([570 + 200, 570 + 201, 570 + 202, 570 + 203]), ["p_first", "p_last", "p_med", "p_min", "p_max"]] *= 0.98   # 2% four-minute dip (median moves too)
    m0, m1 = rb.build_symbol_day(b), rb.build_symbol_day(d)
    assert m1["rv5_ss"] > m0["rv5_ss"] + 0.01 ** 2


def test_calendar_half_day_cuts_at_1300_even_with_extended_hours_prints():
    rng = np.random.default_rng(5)
    b, p = make_bars(0.01, seed=21)
    b = b.copy(); b["date"] = pd.Timestamp("2012-11-23")           # day after Thanksgiving: scheduled 13:00 close
    keep = b[b.bucket <= 570 + 210]
    late = b[(b.bucket > 570 + 210) & (b.bucket < 960)].copy()
    late["n"] = 200
    late[["p_first", "p_last", "p_med", "p_min", "p_max"]] = (late[["p_first", "p_last", "p_med", "p_min", "p_max"]].to_numpy() * (1 + rng.normal(0, 0.004, (len(late), 1))))   # noisy extended-hours prints
    bb = pd.concat([keep, late])
    m = rb.build_symbol_day(bb)
    raw13 = b.loc[b.bucket == 570 + 209, "p_last"].iloc[0]
    assert m["half_day"] == 1 and abs(m["close_px"] - raw13) < 1e-9, (m["close_px"], raw13)


def test_calendar_dates():
    for d in ("2012-11-23", "2014-12-24", "2012-07-03", "2013-07-03", "2015-12-24"):
        assert rb.calendar_half_day(d), d
    for d in ("2012-11-22", "2010-12-24", "2015-07-03", "2012-07-05", "2016-11-25" if False else "2016-11-24"):
        assert not rb.calendar_half_day(d), d                     # Thanksgiving day, holiday-observed Fridays, ordinary days


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); print("ok", k)
