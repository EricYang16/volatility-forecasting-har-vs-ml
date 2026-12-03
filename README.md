# Forecasting stock-market volatility: does machine learning beat a classic model?

An out-of-sample study of daily volatility forecasts for SPY and 10 other ETFs, 2003-2026, built on 24 million one-minute trade records (WRDS TAQ).

**Short answer.** Giving a classic model (HAR) better inputs improved forecasts a lot and consistently. Machine learning on top of that added nothing.

![Out-of-sample forecast error by model](docs/qlike_spy.png)

*SPY, QLIKE loss, lower is better. The two periods are different market regimes: compare models within a period, not across periods.*

## Main findings (SPY; each number comes from a single run of frozen code)
| Question | Validation 2018-21 | Holdout 2022-26 | Result |
|---|---|---|---|
| Does adding semivariance, jump, leverage, VIX and calendar terms to HAR (HAR-X) improve 1-day / 5-day forecasts by at least 5%? | +10.7% / +8.9% | +20.3% / +15.2% | **Yes**, significant in both periods after multiple-testing correction |
| Does ridge regression or LightGBM beat HAR-X by at least 2%? | no | no (LightGBM significantly worse at 1 day) | **No** |
| Does SPX option-implied volatility add at least 2%? | +3.7% at 1 day | +2.0%, not significant | **Not established** |
| Does HAR beat naive, EWMA and GJR-GARCH at 1 and 5 days? | yes | no (tied with GJR-GARCH at 5 days) | **Not established** |

* Across the 10 other ETFs the same code gives the same direction: HAR-X beats HAR at the 1-day horizon in all 11 ETFs in both periods, and no ML model beats HAR-X in both periods for any ETF. These ETFs are highly correlated, so this is robustness, not 11 independent confirmations.
* *Exploratory:* using the forecasts to target 10% portfolio volatility cut SPY's annualized volatility from 17-21% to about 9% and its maximum drawdown from -36% / -27% to about -13%, but did not improve the Sharpe ratio versus buy-and-hold.

## How the study was run
* **Data.** TAQ trades aggregated to one-minute bars; daily realized variance from 5-minute returns (averaged over 5 sampling offsets), plus semivariances, bipower jump share and realized quarticity. Early-close sessions are handled explicitly and isolated bad prints are removed by an interior-only rule. A second WRDS product (Intraday Indicators) was audited and **rejected**: its volatility field scales with the number of events, its high/low prices contain bad prints, and its trade counts are about 9x too large in 2009-2013.
* **Protocol.** Written and hash-frozen before the validation and holdout periods were opened: targets (log average realized variance over the next 1, 5, 22 sessions), models, QLIKE loss, Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction, Holm correction, and exact pass/fail rules. Expanding-window walk-forward with annual refits and a purge so no training label overlaps the test period. Each stage is run once per symbol; the code checks the hash lock and refuses re-runs.
* **Models.** Naive realized variance, EWMA, GJR-GARCH, HAR (logs), HAR-X, ridge, LightGBM, and HAR-X plus LightGBM on its residuals.
* **Testing and review.** 17 unit tests (synthetic price paths with known variance, spike and jump handling, early closes, truncation and perturbation no-look-ahead tests, planted-leak detection). Two adversarial code reviews, done by separate AI reviewer agents given the code and protocol, found 18 issues before any out-of-sample data was opened (for example inconsistent forecast calibration across models, and early-close sessions inflating realized variance about 3x); all were fixed or disclosed and the protocol was re-frozen.

## Limitations
1. Some design choices (restricting the HAR-benchmark test to 1 and 5 days; the HAR-X + LightGBM variant) were made after seeing 2006-2017 development results; validation and holdout were unseen when the protocol was frozen.
2. The minute grid is shifted about 30 seconds by a rounding bucket, and the "close" is the last trade at or before 16:00:00, cents from the official close.
3. Option data end 2025-08-29, so the holdout option test covers 2022-01 to 2025-08. Non-SPY ETFs use SPX implied vol as a market feature.
4. Strategy results use price returns without dividends.
5. Why machine learning does not help is interpretation, not something this study tested.

## Repository
```
vol_ml/       extraction, rv_build, vol_data, vol_models, run_dev, run_final, report, protocol_v1.0.json + .lock
tests/        unit and leakage tests
build/vol/    published aggregate results (final_*.json); data files are git-ignored
vol_ml/FINAL_REPORT.md   full write-up     vol_ml/REPORT_v1.0.md   all result tables
docs/DATA.md  data sources, licensing, reproduction steps
```
Requires Python 3.11+ and `pip install -r requirements.txt`. Licensed data are not included; see [docs/DATA.md](docs/DATA.md).

Parts of the code and analysis were developed with an AI coding assistant; all results come from the committed code. Not investment advice.
