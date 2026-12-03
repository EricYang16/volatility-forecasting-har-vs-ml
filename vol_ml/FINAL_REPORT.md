# Forecasting equity-index volatility: HAR vs. extended HAR vs. machine learning (SPY + 10 ETFs, 2003-2026)

All numbers below are produced by the frozen code (`vol_ml/protocol_v1.0.json`, hash lock `vol_ml/protocol_v1.0.lock`, checked by `run_final.py` before every stage). Full tables: `vol_ml/REPORT_v1.0.md`. Raw outputs: `build/vol/final_{validation,holdout}_{SYMBOL}.json`.

## 1. What was done
- **Data.** WRDS TAQ millisecond trades, 2003-09-10 to 2026-12-01, aggregated server-side to 1-minute bars for 12 ETFs (24.3M rows). Open-to-close realized variance from 5-minute returns, averaged over 5 sampling offsets; semivariances, bipower variation/jump share, realized quarticity, noise proxy; 50 early-close sessions handled explicitly; isolated bad prints removed by an interior-only rule. Extras: FRED VIX, OptionMetrics SPX 30/91-day ATM implied vol and 25-delta skew (to 2025-08-29), calendar features, T-bill rate.
- **A data source that was rejected.** The WRDS Intraday Indicators product was checked and not used as a target: its `ivol` fields are per-event variances whose scale depends on how many quotes/trades occurred (SPY daily "volatility" of ~8% when scaled up), its high/low prices contain bad prints (225 SPY days with >10% range), and its trade counts are ~9x too large in 2009-2013 compared with TAQ.
- **Protocol.** Targets are log average RV over the next 1, 5 and 22 sessions. Expanding-window walk-forward, annual refit, target-window purge. Development 2006-2017 (used to settle the design, disclosed), validation 2018-2021 and holdout 2022-01 to 2026-12 each run once per symbol. Loss: QLIKE (primary), log-MSE. Tests: Diebold-Mariano with Harvey-Leybourne-Newbold correction and Newey-West errors, Holm correction. Benchmark ladder: lag-matched RV, EWMA, GJR-GARCH, HAR (log), HAR-X (HAR + semivariance, jump share, quarticity, leverage terms, overnight return, VIX, intraday profile, volume, calendar), ridge, LightGBM, HAR-X + LightGBM on residuals, HAR-X + option implied vol.
- **Process.** Two adversarial code reviews by separate AI reviewer agents (given the code and protocol, not my conclusions) before any validation data was opened. They found 12 + 6 issues, among them: models were converted to variance forecasts with inconsistent smearing procedures (which would have handicapped the ML models), a cleaning rule that erased real spikes and altered closing prices on 6 crisis days, and early-close sessions that inflated realized variance ~3x. All were fixed or disclosed and the protocol was re-frozen. Data-tests: truncation invariance, perturbation-after-t, target formula, planted-leak detection; 17 unit tests.

## 2. Results (SPY; QLIKE, lower is better)
| model | val h=1 | val h=5 | hold h=1 | hold h=5 |
|---|---|---|---|---|
| naive RV | 0.262 | 0.291 | 0.239 | 0.228 |
| EWMA | 0.415 | 0.424 | 0.307 | 0.250 |
| GJR-GARCH | 0.322 | 0.374 | 0.213 | 0.172 |
| HAR | 0.232 | 0.258 | 0.200 | 0.179 |
| **HAR-X** | **0.207** | **0.235** | **0.159** | 0.152 |
| ridge | 0.208 | 0.235 | 0.160 | 0.154 |
| LightGBM | 0.216 | 0.277 | 0.168 | 0.157 |
| HAR-X + LightGBM residual | 0.209 | 0.285 | 0.159 | **0.151** |

Pre-registered hypotheses (pass rule applied by code; cross-stage claims need both stages):
| | Statement | Validation | Holdout | Verdict |
|---|---|---|---|---|
| V1 | HAR beats naive, EWMA, GJR at h=1,5 | pass | **fail** (GJR statistically tied with HAR at h=5; -3.9%) | not supported |
| V2 | HAR-X beats HAR by >=5% at h=1 and 5 | pass (+10.7%, +8.9%) | pass (+20.3%, +15.2%) | **supported**, Holm p < 0.002 |
| V3 | an ML model beats HAR-X by >=2% | fail | fail (LightGBM significantly worse, -5.2% at h=1, Holm p = 0.001) | **not supported** |
| V4 | option implied vol adds to HAR-X by >=2% | pass at h=1 (+3.7%, Holm p = 0.043) | fail (+2.0%, p = 0.63) | not supported |
- At the 22-day horizon the extended models do not help (HAR-X vs HAR +1.4% in holdout, -7.6% in validation; simple smoothing is competitive).
- **Robustness (10 more ETFs, same frozen code; highly correlated, not independent evidence).** HAR-X beats HAR at h=1 in all 11 ETFs in both stages (by 3.6-20%); the full pre-registered V2 rule (both horizons, Holm-significant, both stages) holds for 5 of 11. No ML model beats HAR-X in both stages for any ETF (0 of 11 for V3).
- **V5 (exploratory, SPY): volatility-targeted exposure** (10% target, scale-down only, 1 bp costs, T-bill for the rest). It cuts annualized volatility from 21% to 8-9% in validation and from 17% to 9% in holdout, and maximum drawdown from -36% to -13% (validation) and -27% to -13% (holdout). Sharpe vs. buy-and-hold is not improved (holdout excess-return Sharpe 0.17-0.27 vs 0.28), and HAR-X-driven exposure is not distinguishable from HAR-driven exposure (paired bootstrap CIs include 0).

## 3. Conclusion
Adding semivariance, jump, leverage, VIX and calendar information to HAR delivers a large, stable, statistically significant gain at 1-5 day horizons on SPY and generalizes across ETFs. Flexible models (ridge, LightGBM) add nothing on top of that linear model out of sample, and trees fitted directly on log variance are worse because they cannot extrapolate across volatility regimes. Option implied vol helps in one stage and not the other, so it is not claimed. Better variance forecasts did not translate into a better Sharpe for volatility targeting; they mostly control risk.

## 4. Limitations (all disclosed in the protocol)
1. Design choices (V1 horizon restriction, the HAR-X + LightGBM variant) were made after seeing the 2006-2017 development results; validation/holdout were unseen when the protocol was frozen. 2. The minute buckets were built with PostgreSQL rounding, so the 1-minute grid is shifted ~30 s and the "close" is the last trade at or before 16:00:00 (cents from the official close); re-extraction was not worth the effect on RV. 3. Option implied volatility ends 2025-08-29; the holdout option test covers 2022-01 to 2025-08. 4. Strategy results use price returns without dividends. 5. 11 ETFs are highly correlated; ETFs other than SPY use SPX implied vol as a market feature. 6. Explanations of why ML does not help are interpretation, not tested.
