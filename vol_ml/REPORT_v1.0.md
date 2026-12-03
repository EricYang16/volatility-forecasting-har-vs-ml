# Volatility forecasting: results under protocol v1.0 (auto-generated tables)

## Validation 2018-2021 (SPY)

Scored rows h=1/5/22: [1007, 1003, 986]

| model | QLIKE h=1 | QLIKE h=5 | QLIKE h=22 |
|---|---|---|---|
| naive | 0.2618 | 0.2913 | 0.8292 |
| ewma | 0.4145 | 0.4240 | 0.8489 |
| gjr | 0.3220 | 0.3741 | 0.7274 |
| har | 0.2315 | 0.2581 | 0.6546 |
| harx | 0.2067 | 0.2351 | 0.7046 |
| ridge | 0.2079 | 0.2347 | 0.6970 |
| lgbm | 0.2159 | 0.2773 | 0.9420 |
| harx_lgbm | 0.2091 | 0.2849 | 0.8271 |

**V1** stage verdict: True

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | har vs naive | 11.61 | 3.38 | 0.0023 |
| 1 | har vs ewma | 44.16 | 5.46 | 0.0000 |
| 1 | har vs gjr | 28.12 | 3.68 | 0.0012 |
| 5 | har vs naive | 11.39 | 2.59 | 0.0163 |
| 5 | har vs ewma | 39.12 | 3.67 | 0.0012 |
| 5 | har vs gjr | 31.01 | 2.65 | 0.0163 |
| 22 | har vs naive | 21.06 | 3.51 | n/a |
| 22 | har vs ewma | 22.89 | 3.70 | n/a |
| 22 | har vs gjr | 10.01 | 1.12 | n/a |

**V2** stage verdict: True

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | harx vs har | 10.68 | 3.86 | 0.0002 |
| 5 | harx vs har | 8.92 | 3.16 | 0.0016 |
| 22 | harx vs har | -7.64 | -1.92 | n/a |

**V3** stage verdict: False

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | ridge vs harx | -0.58 | -1.97 | 0.4409 |
| 1 | lgbm vs harx | -4.42 | -1.73 | 0.6772 |
| 1 | harx_lgbm vs harx | -1.15 | -0.97 | 1.0000 |
| 5 | ridge vs harx | 0.16 | 0.28 | 1.0000 |
| 5 | lgbm vs harx | -17.95 | -1.53 | 0.8830 |
| 5 | harx_lgbm vs harx | -21.20 | -1.47 | 0.8830 |
| 22 | ridge vs harx | 1.07 | 1.08 | 1.0000 |
| 22 | lgbm vs harx | -33.69 | -1.07 | 1.0000 |
| 22 | harx_lgbm vs harx | -17.38 | -1.02 | 1.0000 |

**V4** stage verdict: True

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | harx_opt vs harx | 3.67 | 2.45 | 0.0433 |
| 5 | harx_opt vs harx | 5.56 | 1.29 | 0.3918 |
| 22 | harx_opt vs harx | 6.94 | 1.26 | 0.3918 |

**V5 strategy (exploratory)**

| strategy | Sharpe (excess) | ann. vol | max DD | avg exposure |
|---|---|---|---|---|
| buy_hold | 0.62 | 0.213 | -0.364 | 1.00 |
| naive | 0.48 | 0.083 | -0.120 | 0.56 |
| har | 0.61 | 0.086 | -0.126 | 0.62 |
| harx | 0.56 | 0.084 | -0.131 | 0.60 |
| ridge | 0.55 | 0.084 | -0.131 | 0.60 |
| harx_lgbm | 0.48 | 0.087 | -0.149 | 0.60 |

- naive minus HAR Sharpe: -0.134, 95% CI [-0.292, +0.013]
- harx minus HAR Sharpe: -0.051, 95% CI [-0.129, +0.031]
- ridge minus HAR Sharpe: -0.062, 95% CI [-0.142, +0.014]
- harx_lgbm minus HAR Sharpe: -0.134, 95% CI [-0.234, -0.030]

## Holdout 2022-01..2026-12 (SPY)

Scored rows h=1/5/22: [1232, 1228, 1211]

| model | QLIKE h=1 | QLIKE h=5 | QLIKE h=22 |
|---|---|---|---|
| naive | 0.2386 | 0.2281 | 0.2189 |
| ewma | 0.3065 | 0.2504 | 0.2256 |
| gjr | 0.2127 | 0.1721 | 0.1940 |
| har | 0.1997 | 0.1788 | 0.1881 |
| harx | 0.1592 | 0.1516 | 0.1855 |
| ridge | 0.1601 | 0.1537 | 0.1868 |
| lgbm | 0.1676 | 0.1574 | 0.1886 |
| harx_lgbm | 0.1586 | 0.1507 | 0.1897 |

**V1** stage verdict: False

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | har vs naive | 16.30 | 5.20 | 0.0000 |
| 1 | har vs ewma | 34.84 | 4.68 | 0.0000 |
| 1 | har vs gjr | 6.12 | 1.23 | 0.4343 |
| 5 | har vs naive | 21.62 | 5.26 | 0.0000 |
| 5 | har vs ewma | 28.61 | 3.79 | 0.0005 |
| 5 | har vs gjr | -3.87 | -0.73 | 0.4671 |
| 22 | har vs naive | 14.07 | 1.31 | n/a |
| 22 | har vs ewma | 16.61 | 1.89 | n/a |
| 22 | har vs gjr | 3.05 | 0.55 | n/a |

**V2** stage verdict: True

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | harx vs har | 20.28 | 5.46 | 0.0000 |
| 5 | harx vs har | 15.20 | 4.21 | 0.0000 |
| 22 | harx vs har | 1.37 | 0.23 | n/a |

**V3** stage verdict: False

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | ridge vs harx | -0.58 | -1.75 | 0.5675 |
| 1 | lgbm vs harx | -5.24 | -3.80 | 0.0014 |
| 1 | harx_lgbm vs harx | 0.41 | 0.52 | 1.0000 |
| 5 | ridge vs harx | -1.40 | -1.96 | 0.3996 |
| 5 | lgbm vs harx | -3.85 | -1.42 | 0.7998 |
| 5 | harx_lgbm vs harx | 0.62 | 0.56 | 1.0000 |
| 22 | ridge vs harx | -0.69 | -1.50 | 0.7998 |
| 22 | lgbm vs harx | -1.66 | -0.40 | 1.0000 |
| 22 | harx_lgbm vs harx | -2.25 | -0.77 | 1.0000 |

**V4** stage verdict: False

| h | comparison | improvement % | DM stat | Holm p |
|---|---|---|---|---|
| 1 | harx_opt vs harx | 1.97 | 1.26 | 0.6281 |
| 5 | harx_opt vs harx | 1.37 | 0.66 | 0.9443 |
| 22 | harx_opt vs harx | -1.22 | -0.72 | 0.9443 |

**V5 strategy (exploratory)**

| strategy | Sharpe (excess) | ann. vol | max DD | avg exposure |
|---|---|---|---|---|
| buy_hold | 0.28 | 0.173 | -0.270 | 1.00 |
| naive | 0.27 | 0.095 | -0.123 | 0.65 |
| har | 0.18 | 0.091 | -0.129 | 0.64 |
| harx | 0.17 | 0.092 | -0.133 | 0.65 |
| ridge | 0.18 | 0.093 | -0.132 | 0.65 |
| harx_lgbm | 0.20 | 0.093 | -0.139 | 0.65 |

- naive minus HAR Sharpe: +0.086, 95% CI [-0.048, +0.224]
- harx minus HAR Sharpe: -0.005, 95% CI [-0.057, +0.063]
- ridge minus HAR Sharpe: -0.003, 95% CI [-0.050, +0.058]
- harx_lgbm minus HAR Sharpe: +0.021, 95% CI [-0.042, +0.118]

## Cross-stage verdict (both stages required)

- V1: validation True, holdout False => supported: False
- V2: validation True, holdout True => supported: True
- V3: validation pairs [], holdout pairs [] => supported (same model@horizon in both): False []
- V4: validation pairs ['harx_opt@h1'], holdout pairs [] => supported (same model@horizon in both): False []

## Robustness ETFs (same frozen code; correlated assets, not independent samples)

| symbol | V2 val/hold | V3 val/hold | V4 val/hold |
|---|---|---|---|
| QQQ | (True, True) | (False, False) | (False, False) |
| IWM | (True, True) | (False, False) | (False, False) |
| DIA | (True, True) | (False, False) | (False, False) |
| EFA | (False, True) | (False, False) | (False, True) |
| EEM | (True, False) | (False, False) | (False, False) |
| TLT | (False, True) | (False, False) | (False, False) |
| GLD | (False, True) | (False, False) | (False, False) |
| XLF | (True, True) | (False, True) | (False, False) |
| XLE | (False, False) | (False, False) | (False, False) |
| XLK | (True, False) | (False, False) | (False, False) |