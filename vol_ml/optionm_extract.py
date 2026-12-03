"""Pull OptionMetrics standardized IV surface (vsurfd) for SPX (108105) and SPY (109820), 2003-09..2025-08, days<=182, all deltas.
Run: .\.venv_wrds\Scripts\python.exe vol_ml\optionm_extract.py   (needs WRDS_USER/WRDS_PASS in the environment)
Output: build/vol/optionm/vsurf_{year}.parquet (resumable)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wrds_conn import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/vol/optionm"; OUT.mkdir(parents=True, exist_ok=True)
db = connect()
for y in range(2003, 2026):
    f = OUT / f"vsurf_{y}.parquet"
    if f.exists():
        continue
    q = f"select secid, date, days, delta, impl_volatility, cp_flag from optionm.vsurfd{y} where secid in (108105, 109820) and days <= 182 and date >= '2003-09-01'"
    df = db.raw_sql(q)
    df.to_parquet(f, index=False)
    print(y, len(df), df.date.min(), df.date.max(), flush=True)
print("DONE")
