"""Clean TAQ 1-minute bars and build daily realized-volatility measures (open-to-close session 09:30-16:00 ET).
Pure functions (testable): minute_prices, clean_prices, daily_measures. Main builds build/vol/rv_daily.parquet for all extracted symbols.

Conventions
- Pvec has 391 points: Pvec[0] = first trade of the 09:30 minute (open proxy), Pvec[i] (1<=i<=389) = last trade of minute 09:30+i-1 (price at 09:30+i),
  Pvec[390] = closing print at 16:00 (bucket 960) if present else last trade of minute 15:59. Missing minutes are forward-filled (never back-filled).
- Bucketing note: the server-side bucket was computed with (epoch/60)::int, which ROUNDS. Bucket b therefore covers [b-0.5, b+0.5) minutes; the grid is a regular 1-minute grid shifted ~30 s, and bucket 960 holds trades 15:59:30-16:00:00 (its last trade = last trade <= 16:00:00.000, not the official closing-auction print). Documented limitation; RV is unaffected to first order.
- Cleaning (interior points only; open/close points untouched): in-minute last-vs-median > 1% -> median; deviation from full-window centred 11-minute median > 3% -> that median.
- Half-days: sessions with no trades after ~15:00 are truncated to the traded part and scaled to a 390-minute equivalent.
- Everything is computed from that day's bars only, so a day's measures cannot depend on later days (tested)."""
import glob
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OPEN_BUCKET, CLOSE_BUCKET = 570, 960   # minutes since midnight; 570 = 09:30, 960 = 16:00 print
N_MIN = 390


def minute_prices(b):
    """b: DataFrame for ONE symbol-day with columns bucket,p_first,p_last,p_med,n. Returns (Pvec[391], n_trades_vec[390], flags dict)."""
    b = b.sort_values("bucket")
    idx = b["bucket"].to_numpy() - OPEN_BUCKET                  # 0..389 for 09:30..15:59, 390 for the 16:00 print
    last = np.full(N_MIN + 1, np.nan); med = np.full(N_MIN + 1, np.nan); cnt = np.zeros(N_MIN + 1)
    ok = (idx >= 0) & (idx <= N_MIN)
    last[idx[ok]] = b["p_last"].to_numpy(float)[ok]; med[idx[ok]] = b["p_med"].to_numpy(float)[ok]; cnt[idx[ok]] = b["n"].to_numpy(float)[ok]
    first_open = b["p_first"].to_numpy(float)[idx == 0]
    P = np.full(N_MIN + 1, np.nan)
    P[1:N_MIN] = last[0:N_MIN - 1]                                                       # Pvec[i] = last trade of minute i-1 (i=1..389)
    medP = np.full(N_MIN + 1, np.nan); medP[1:N_MIN] = med[0:N_MIN - 1]
    # final point: closing print if available, else last trade of minute 15:59 (index 389)
    P[N_MIN] = last[N_MIN] if not np.isnan(last[N_MIN]) else last[N_MIN - 1]
    medP[N_MIN] = med[N_MIN] if not np.isnan(med[N_MIN]) else med[N_MIN - 1]
    P[0] = first_open[0] if len(first_open) else np.nan
    medP[0] = P[0]
    return P, medP, cnt


def clean_prices(P, medP, thr_in=0.01, thr_roll=0.03, win=11, edge=5):
    """Return (cleaned forward-filled price vector, n_replaced). Interior points only: the first and last `edge` points (open / close) are never altered.
    Rule 1: last trade of a minute deviating from that minute's median trade by more than thr_in (log) -> median.
    Rule 2: price deviating from the centred 11-minute rolling median by more than thr_roll (log) -> rolling median (removes isolated gross bad prints only)."""
    P = P.copy(); n_rep = 0
    interior = np.zeros(len(P), bool); interior[edge:len(P) - edge] = True
    dev = np.abs(np.log(P / medP))
    bad_in = np.isfinite(dev) & (dev > thr_in) & interior
    P[bad_in] = medP[bad_in]; n_rep += int(bad_in.sum())
    s = pd.Series(P)
    rm = s.rolling(win, center=True, min_periods=win).median()          # full windows only (no truncated windows at the edges)
    d2 = np.abs(np.log(s / rm)).to_numpy()
    bad = np.isfinite(d2) & (d2 > thr_roll) & interior
    s[bad] = rm[bad]; n_rep += int(bad.sum())
    s = s.ffill()
    return s.to_numpy(), n_rep


def _rets(Pc, step, off):
    pts = Pc[off::step] if off < len(Pc) else np.array([])
    pts = pts[np.isfinite(pts)]
    return np.diff(np.log(pts)) if len(pts) > 1 else np.array([])


def daily_measures(Pc, step_main=5):
    """Pc: cleaned 391-point price vector. Returns dict of realized measures (variance units, i.e. squared log returns)."""
    out = {}
    # main 5-min grid, subsampled over the 5 offsets (each offset rescaled to the full 390-minute session)
    rvs, pos, neg, bpv, rq, sk, ku = [], [], [], [], [], [], []
    for off in range(step_main):
        r = _rets(Pc, step_main, off)
        if len(r) < 5:
            continue
        scale = N_MIN / (step_main * len(r))
        rv = float((r ** 2).sum()) * scale
        rvs.append(rv); pos.append(float((r[r > 0] ** 2).sum()) * scale); neg.append(float((r[r < 0] ** 2).sum()) * scale)
        n = len(r)
        bpv.append((math.pi / 2) * (n / (n - 1)) * float((np.abs(r[1:]) * np.abs(r[:-1])).sum()) * scale)
        rq.append((n / 3.0) * float((r ** 4).sum()) * scale ** 2)
        if rv > 0:
            sk.append(float(np.sqrt(n) * (r ** 3).sum() / (r ** 2).sum() ** 1.5)); ku.append(float(n * (r ** 4).sum() / (r ** 2).sum() ** 2))
    if not rvs:
        return None
    out["rv5_ss"] = float(np.mean(rvs)); out["rv5"] = rvs[0]
    out["rsv_pos"] = float(np.mean(pos)); out["rsv_neg"] = float(np.mean(neg))
    out["bpv5"] = float(np.mean(bpv)); out["jump5"] = max(out["rv5_ss"] - out["bpv5"], 0.0)
    out["rq5"] = float(np.mean(rq)); out["rskew5"] = float(np.mean(sk)) if sk else np.nan; out["rkurt5"] = float(np.mean(ku)) if ku else np.nan
    r1 = _rets(Pc, 1, 0)
    out["rv1"] = float((r1 ** 2).sum()) * N_MIN / len(r1) if len(r1) else np.nan   # scaled to a 390-minute equivalent (matters on half-days)
    for step in (15,):
        vs = []
        for off in range(step):
            r = _rets(Pc, step, off)
            if len(r) >= 3:
                vs.append(float((r ** 2).sum()) * N_MIN / (step * len(r)))
        out[f"rv{step}_ss"] = float(np.mean(vs)) if vs else np.nan
    # intraday pieces (5-min grid, offset 0): first 30 min (6 returns) and last 60 min (12 returns)
    r5 = _rets(Pc, 5, 0)
    out["rv_first30"] = float((r5[:6] ** 2).sum()) if len(r5) >= 6 else np.nan
    out["rv_last60"] = float((r5[-12:] ** 2).sum()) if len(r5) >= 12 else np.nan
    out["ret_oc"] = float(np.log(Pc[-1] / Pc[0])) if np.isfinite(Pc[0]) and np.isfinite(Pc[-1]) else np.nan
    out["open_px"], out["close_px"] = float(Pc[0]), float(Pc[-1])
    out["range1m"] = float(np.log(np.nanmax(Pc) / np.nanmin(Pc)))
    return out


def calendar_half_day(d):
    """NYSE scheduled 13:00 closes: day after Thanksgiving; Dec 24 on Mon-Thu; Jul 3 on Mon-Thu (i.e. Jul 4 on Tue-Fri)."""
    d = pd.Timestamp(d)
    if d.month == 11 and d.dayofweek == 4 and 23 <= d.day <= 29:
        return True
    if d.month == 12 and d.day == 24 and d.dayofweek <= 3:
        return True
    if d.month == 7 and d.day == 3 and d.dayofweek <= 3:
        return True
    return False


def build_symbol_day(b, thr=0.01):
    P, medP, cnt = minute_prices(b)
    if not np.isfinite(P[0]) and not np.isfinite(P[1:]).any():
        return None
    half = 0
    is_cal = "date" in b.columns and len(b) > 0 and calendar_half_day(b["date"].iloc[0])
    if is_cal:                                                        # scheduled 13:00 close: cut at 13:00 (extended-hours prints after the close are ignored)
        cut = 211; half = 1
    else:                                                             # unscheduled early close (e.g. 2003-12-26): density rule, strict threshold
        ref = float(np.median(cnt[30:150]))
        active = np.nonzero(cnt[:N_MIN] >= max(0.3 * ref, 1.0))[0]
        L = int(active.max()) if len(active) else -1
        cut = L + 2 if 0 <= L < 330 else None
        half = 1 if cut is not None else 0
    if cut is not None:
        P, medP = P[:cut], medP[:cut]
    Pc, nrep = clean_prices(P, medP, thr_in=thr)
    m = daily_measures(Pc)
    if m is None:
        return None
    m["n_trades"] = float(cnt.sum()); m["n_min_trading"] = int((cnt[:N_MIN] > 0).sum()); m["n_replaced"] = nrep; m["half_day"] = half
    m["vol_shares"] = float(b["vol"].sum()) if "vol" in b else np.nan
    return m


def main():
    fs = sorted(glob.glob(str(ROOT / "build/vol/taq/bars1m_SPY_QQQ_*.parquet")))
    rows = []
    for f in fs:
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["date"])
        for (sym, dt), b in d.groupby(["symbol", "date"], sort=True):
            m = build_symbol_day(b)
            if m is None:
                continue
            m["symbol"], m["date"] = sym, dt
            rows.append(m)
        print(Path(f).name, len(rows), flush=True)
    out = pd.DataFrame(rows)
    out["symbol"] = out["symbol"].astype(str)
    out.loc[out.symbol == "QQQQ", "symbol"] = "QQQ"       # QQQ traded as QQQQ 2004-12..2011-03; same fund
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    out.to_parquet(ROOT / "build/vol/rv_daily.parquet", index=False)
    print(out.shape)


if __name__ == "__main__":
    main()
