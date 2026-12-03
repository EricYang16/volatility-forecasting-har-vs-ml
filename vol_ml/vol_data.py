"""Assemble the modelling table for one symbol: features known at the CLOSE of day t, targets over days t+1..t+h.
Timing: all features at row t use data with timestamp <= close of day t (RV of session t, VIX close t, OptionMetrics close-t IV surface).
Targets: y_h(t) = log( mean_{k=1..h} RV5ss(t+k) ), RV5ss = open-to-close 5-min subsampled realized variance (sessions t+1..t+h only).
Column naming: f_* features, y_* targets, ys_* raw (non-log) mean RV for QLIKE/ratio evaluation. Row is dropped from target sets if the full horizon is not available."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 5, 22)


def load_rv(symbol="SPY"):
    r = pd.read_parquet(ROOT / "build/vol/rv_daily.parquet")
    r = r[r.symbol == symbol].set_index("date").sort_index()
    return r


def load_vix():
    ext = ROOT / "build/vol/ext"
    out = {}
    for name, f, col in (("vix", "VIXCLS.csv", "VIXCLS"), ("vxv", "VXVCLS.csv", "VXVCLS")):
        d = pd.read_csv(ext / f, parse_dates=["observation_date"]).set_index("observation_date")[col]
        out[name] = pd.to_numeric(d, errors="coerce")
    for name, f in (("vix9d", "VIX9D_History.csv"), ("vix3m", "VIX3M_History.csv")):
        d = pd.read_csv(ext / f); d["DATE"] = pd.to_datetime(d["DATE"], format="%m/%d/%Y")
        out[name] = d.set_index("DATE")["CLOSE"]
    return pd.DataFrame(out).sort_index()


def load_iv(secid=108105):
    fs = sorted((ROOT / "build/vol/optionm").glob("vsurf_*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in fs])
    d = d[(d.secid == secid)]
    d["date"] = pd.to_datetime(d["date"])
    atm = d[(d.delta.abs() == 50)].copy()                 # call delta 50 / put delta -50 ~ ATM
    out = {}
    for days in (30, 91):
        x = atm[atm.days == days].groupby("date").impl_volatility.mean()
        out[f"iv{days}"] = x
    o = pd.DataFrame(out)
    p25 = d[(d.days == 30) & (d.delta == -25)].groupby("date").impl_volatility.mean()
    c25 = d[(d.days == 30) & (d.delta == 25)].groupby("date").impl_volatility.mean()
    o["skew30"] = (p25 - c25)
    return o.sort_index()


def calendar_features(idx):
    f = pd.DataFrame(index=idx)
    for d in (1, 2, 3, 4):
        f[f"f_dow{d}"] = (idx.dayofweek == d).astype(int)
    f["f_mon"] = idx.month
    friday = idx + pd.to_timedelta(4 - idx.dayofweek, unit="D")        # Friday of this Mon-Fri week
    f["f_opex_week"] = ((friday.day >= 15) & (friday.day <= 21)).astype(int)   # week containing the third Friday
    s = pd.Series(idx, index=idx)
    f["f_gap_next"] = s.diff().dt.days.shift(-1).fillna(1).values       # calendar days to the next session (exchange calendar, known at t)
    import rv_build
    nxt = s.shift(-1)
    f["f_half_next"] = [int(rv_build.calendar_half_day(d)) if pd.notna(d) else 0 for d in nxt]   # is the NEXT session a scheduled early close (exchange calendar, known at t)
    f["f_month_end"] = (s.dt.to_period("M") != s.shift(-1).dt.to_period("M")).astype(int).values
    return f


def build(symbol="SPY", with_options=True):
    r = load_rv(symbol)
    idx = r.index
    X = pd.DataFrame(index=idx)
    lrv = np.log(r["rv5_ss"].clip(lower=1e-12))
    X["f_lrv_d"] = lrv
    X["f_lrv_w"] = np.log(r["rv5_ss"].rolling(5).mean().clip(lower=1e-12))
    X["f_lrv_m"] = np.log(r["rv5_ss"].rolling(22).mean().clip(lower=1e-12))
    X["f_lrv_q"] = np.log(r["rv5_ss"].rolling(66).mean().clip(lower=1e-12))
    X["f_lrsv_neg"] = np.log(r["rsv_neg"].clip(lower=1e-12))
    X["f_lrsv_pos"] = np.log(r["rsv_pos"].clip(lower=1e-12))
    X["f_ljump"] = np.log1p(r["jump5"] / r["rv5_ss"].clip(lower=1e-12))       # jump share of the day
    X["f_lrq"] = np.log(r["rq5"].clip(lower=1e-18))
    X["f_lrv1_ratio"] = np.log((r["rv1"] / r["rv5_ss"]).clip(lower=1e-3, upper=1e3))   # noise proxy
    cc = np.log(r["close_px"]).diff()
    X["f_ret_cc"] = cc.fillna(0.0)
    X["f_ret_oc"] = r["ret_oc"]
    X["f_ret_ovn"] = (np.log(r["open_px"]) - np.log(r["close_px"].shift(1))).fillna(0.0)
    X["f_neg_ret_d"] = np.minimum(X["f_ret_cc"], 0.0)
    X["f_neg_ret_w"] = np.minimum(cc.rolling(5).sum(), 0.0).fillna(0.0)
    X["f_lfirst30_share"] = np.log((r["rv_first30"] / r["rv5_ss"]).clip(lower=1e-3, upper=1e3))
    X["f_lvolume"] = np.log(r["n_trades"].clip(lower=1)) - np.log(r["n_trades"].clip(lower=1)).rolling(66).mean()
    v = load_vix().reindex(idx)
    X["f_lvix"] = np.log(v["vix"].ffill() / 100.0)
    X["f_vix_term"] = np.log(v["vxv"].ffill() / v["vix"].ffill())
    if with_options:
        iv = load_iv(108105 if symbol in ("SPY", "QQQ", "IWM", "DIA") else 108105).reindex(idx)
        X["f_liv30"] = np.log(iv["iv30"])
        X["f_iv_term"] = np.log(iv["iv91"] / iv["iv30"])
        X["f_skew30"] = iv["skew30"]
    X = X.join(calendar_features(idx))
    Y = pd.DataFrame(index=idx)
    rv = r["rv5_ss"]
    for h in HORIZONS:
        fwd = rv[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1)        # mean of rv over t+1..t+h
        Y[f"ys_{h}"] = fwd
        Y[f"y_{h}"] = np.log(fwd)
    return X, Y, r


if __name__ == "__main__":
    X, Y, r = build("SPY")
    print(X.shape, Y.shape); print(X.isna().mean().round(3)[lambda s: s > 0])
    X.join(Y).to_parquet(ROOT / "build/vol/model_SPY.parquet")


def load_rf_next(idx):
    """T-bill return earned over (t, t+1]: FRED DTB3 observed at t (percent, annual, act/360) times the calendar-day gap to the next session."""
    d = pd.read_csv(ROOT / "build/vol/ext/DTB3.csv", parse_dates=["observation_date"]).set_index("observation_date")["DTB3"]
    d = pd.to_numeric(d, errors="coerce").reindex(idx.union(d.index)).ffill().reindex(idx)
    gap_next = pd.Series(idx, index=idx).diff().dt.days.shift(-1)
    return (d / 100.0) * gap_next / 360.0
