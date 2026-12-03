# Data and reproduction

**No licensed data is included in this repository.** TAQ and OptionMetrics data may only be used under their own licenses; you need your own access (for example through a university WRDS subscription). Only aggregate results (`build/vol/final_*.json`) are published.

## What was used
| Source | Used for | How it was obtained |
|---|---|---|
| WRDS TAQ millisecond (`taqm_YYYY.ctm_YYYYMMDD`) | 1-minute trade bars for 12 ETFs, 2003-09-10 to 2026-12-01 | `vol_ml/taq_extract.py` (server-side aggregation, resumable) |
| WRDS OptionMetrics (`vsurfd`), SPX | ATM 30/91-day implied vol, 25-delta skew, to 2025-08-29 | `vol_ml/optionm_extract.py` |
| FRED: VIXCLS, VXVCLS, DTB3 | VIX, 3-month VIX, T-bill rate | `vol_ml/fetch_external.sh` |

WRDS credentials are read from the environment (`WRDS_USER`, `WRDS_PASS`); they are never stored in the repository. Use a separate Python environment for the `wrds` package (it pins pandas < 2.3).

## Reproduction order
1. `python vol_ml/taq_extract.py` (several hours; resumable)
2. `python vol_ml/optionm_extract.py` and `bash vol_ml/fetch_external.sh`
3. `python vol_ml/rv_build.py` -> `build/vol/rv_daily.parquet` (daily realized measures)
4. `python tests/test_vol_rv.py` (standalone) and `python tests/test_vol_data.py` (needs steps 1-3)
5. `python vol_ml/run_dev.py`, then for each symbol `python vol_ml/run_final.py validation SPY` and `python vol_ml/run_final.py holdout SPY`, then `python vol_ml/report.py`

## Notes on the frozen protocol
`vol_ml/protocol_v1.0.lock` stores SHA-256 hashes of the protocol, code, tests and three input data files. `run_final.py` refuses to run if a hash differs, refuses to run a (stage, symbol) twice, and requires an empty file `vol_ml/UNLOCK_VOL_HOLDOUT` plus a finished validation run before the holdout. If you re-extract the data yourself the data hashes will differ from the published lock: regenerate the lock and treat your run as a new protocol freeze. The extraction used a PostgreSQL minute bucket that rounds (a documented limitation).
