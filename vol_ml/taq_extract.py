"""Extract 1-minute trade bars from WRDS TAQ millisecond (taqm_YYYY.ctm_YYYYMMDD), aggregated on the SERVER.
Run with the WRDS env:  .\.venv_wrds\Scripts\python.exe vol_ml\taq_extract.py --symbols SPY --start 2003-09-10 --end 2026-12-01
Output: build/vol/taq/bars1m_{SYMBOL}_{YYYY}.parquet (one file per symbol-year, appended per day), resumable via build/vol/taq/done_{SYMBOL}.txt.
Per (day, symbol, minute bucket 09:30..15:59 plus a separate row for the 16:00:00 closing print): first/last/median/min/max price, trade count, share volume.
Filters: tr_corr='00' (uncorrected/valid trades only), price>0, sym_suffix is null (common ETF share class), 09:30:00 <= time_m <= 16:00:00.
Sale-condition filtering is NOT applied on the server; the raw median/min/max are kept so downstream cleaning (see vol_ml/taq_clean.py) can decide.
Credentials come from ~/.pgpass (created by wrds). Nothing is read from or written to the environment about passwords."""
import argparse, sys, time
from pathlib import Path
import pandas as pd
import wrds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/vol/taq"

SQL = """
select sym_root as symbol, bucket,
       (array_agg(price order by time_m, tr_seqnum))[1]      as p_first,
       (array_agg(price order by time_m desc, tr_seqnum desc))[1] as p_last,
       percentile_cont(0.5) within group (order by price)    as p_med,
       min(price) as p_min, max(price) as p_max,
       count(*) as n, sum(size) as vol
from (select sym_root, price, size, time_m, tr_seqnum,
             (extract(epoch from time_m) / 60)::int as bucket
      from {table}
      where sym_root in ({syms}) and sym_suffix is null and tr_corr = '00' and price > 0
        and time_m >= '09:30:00' and time_m <= '16:00:00') s
group by sym_root, bucket
order by sym_root, bucket
"""


def trading_days(db, year, start, end):
    tabs = db.list_tables(library=f"taqm_{year}")
    days = sorted(t[4:] for t in tabs if t.startswith("ctm_") and len(t) == 12 and t[4:].isdigit())
    days = [pd.Timestamp(d) for d in days]
    return [d for d in days if pd.Timestamp(start) <= d <= pd.Timestamp(end)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="SPY")
    ap.add_argument("--start", default="2003-09-10")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--max-days", type=int, default=0, help="stop after N new days (for timing tests)")
    a = ap.parse_args()
    syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    done_f = OUT / f"done_{'_'.join(syms)}.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    db = wrds.Connection()
    n_new, t_start = 0, time.time()
    for year in range(pd.Timestamp(a.start).year, pd.Timestamp(a.end).year + 1):
        rows = []
        for d in trading_days(db, year, a.start, a.end):
            tag = d.strftime("%Y%m%d")
            if tag in done:
                continue
            q = SQL.format(table=f"taqm_{year}.ctm_{tag}", syms=",".join(f"'{s}'" for s in syms))
            t0 = time.time()
            try:
                df = db.raw_sql(q)
            except Exception as e:
                print(tag, "FAILED", repr(e)[:200], flush=True)
                db.close(); db = wrds.Connection(); continue
            df["date"] = d
            rows.append(df)
            done.add(tag); n_new += 1
            print(f"{tag} rows={len(df)} {time.time()-t0:.1f}s", flush=True)
            if len(rows) >= 20 or (a.max_days and n_new >= a.max_days):
                flush(rows, year, syms, done_f, done); rows = []
            if a.max_days and n_new >= a.max_days:
                print(f"timing test: {n_new} days in {time.time()-t_start:.0f}s"); return
        flush(rows, year, syms, done_f, done)


def flush(rows, year, syms, done_f, done):
    if not rows:
        return
    new = pd.concat(rows, ignore_index=True)
    f = OUT / f"bars1m_{'_'.join(syms)}_{year}.parquet"
    if f.exists():
        old = pd.read_parquet(f)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(["symbol", "date", "bucket"], keep="last")
    new.to_parquet(f, index=False)
    done_f.write_text("\n".join(sorted(done)))


if __name__ == "__main__":
    main()
