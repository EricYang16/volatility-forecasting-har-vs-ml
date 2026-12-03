"""Leak tests for vol_ml/vol_data.py. Run: .venv/Scripts/python.exe -I tests/test_vol_data.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vol_ml"))
import vol_data as vd


def test_target_formula():
    X, Y, r = vd.build("SPY")
    rv = r["rv5_ss"]
    for t in (100, 2000, 5000):
        for h in vd.HORIZONS:
            assert abs(Y[f"ys_{h}"].iloc[t] - rv.iloc[t + 1:t + 1 + h].mean()) < 1e-15
            assert abs(Y[f"y_{h}"].iloc[t] - np.log(rv.iloc[t + 1:t + 1 + h].mean())) < 1e-12
    for h in vd.HORIZONS:                                   # last h rows have no full-horizon target
        assert Y[f"y_{h}"].iloc[-h:].isna().all()


def test_features_truncation_invariant():
    X, Y, r = vd.build("SPY")
    T = 3000
    orig = vd.load_rv
    vd.load_rv = lambda symbol="SPY": orig(symbol).iloc[:T + 1]
    try:
        Xt, Yt, _ = vd.build("SPY")
    finally:
        vd.load_rv = orig
    a, b = X.iloc[:T + 1], Xt
    cols = [c for c in X.columns if c not in ("f_gap_next", "f_month_end")]   # calendar columns use the exchange calendar (next session date), not data
    d = (a[cols] - b[cols]).abs().max().max()
    assert d < 1e-12, d


def test_perturbation_after_t_does_not_change_features_at_t():
    X, Y, r = vd.build("SPY")
    T = 3000
    orig = vd.load_rv
    def pert(symbol="SPY"):
        z = orig(symbol).copy()
        z.iloc[T + 1:, z.columns.get_indexer(["rv5_ss", "rsv_neg", "rsv_pos", "jump5", "rq5", "rv1", "ret_oc", "close_px", "open_px", "rv_first30", "n_trades"])] *= 7.0
        return z
    vd.load_rv = pert
    try:
        Xp, _, _ = vd.build("SPY")
    finally:
        vd.load_rv = orig
    cols = [c for c in X.columns if c not in ("f_gap_next", "f_month_end")]
    assert (X[cols].iloc[:T + 1] - Xp[cols].iloc[:T + 1]).abs().max().max() < 1e-12


def test_planted_leak_is_detected():
    # a feature that peeks at tomorrow's RV must correlate ~1 with the target; verify the real features do not
    X, Y, r = vd.build("SPY")
    d = X.join(Y).dropna()
    best = max(abs(np.corrcoef(d[c], d["y_1"])[0, 1]) for c in X.columns if c.startswith("f_") and c not in ("f_dow", "f_mon"))
    assert best < 0.95, best                                # legitimate persistence is high (~0.8-0.9) but not a leak
    leak = r["rv5_ss"].shift(-1).reindex(d.index)
    assert abs(np.corrcoef(np.log(leak), d["y_1"])[0, 1]) > 0.999


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); print("ok", k)
