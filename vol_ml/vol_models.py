"""Walk-forward volatility forecasting engine (expanding window, annual refit, purge = horizon).
Models: naive (lag-matched RV), ewma, gjr (GJR-GARCH on close-to-close returns), har (log HAR), harx, harx_opt, ridge, lgbm (direct), harx_lgbm (HAR-X + LightGBM on residuals).
Every model forecasts y_h = log mean RV(t+1..t+h) from information at the close of t.
Variance forecast for QLIKE = exp(pred) * s_t where s_t is the SAME past-only scheme for every model: the expanding mean (min 120 obs) of exp(realised log error)
over earlier forecasts whose target windows had already ended (lag h). No model gets a different smearing procedure.
Predictions are produced for rows with date in [warm_start, end]; scoring uses [score_start, end] with the target window inside the stage."""
import math
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
HAR = ["f_lrv_d", "f_lrv_w", "f_lrv_m"]
FX = HAR + ["f_lrsv_neg", "f_lrsv_pos", "f_ljump", "f_lrq", "f_lrv1_ratio", "f_ret_cc", "f_ret_ovn", "f_neg_ret_d", "f_neg_ret_w",
            "f_lfirst30_share", "f_lvolume", "f_lvix", "f_dow1", "f_dow2", "f_dow3", "f_dow4", "f_half_next", "f_opex_week", "f_gap_next", "f_month_end", "f_lrv_q"]
OPT = ["f_liv30", "f_iv_term", "f_skew30"]
MODELS = ("naive", "ewma", "gjr", "har", "harx", "harx_opt", "ridge", "lgbm", "harx_lgbm")
LGB_PARAMS = dict(n_estimators=200, learning_rate=0.03, max_depth=3, num_leaves=8, min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
SMEAR_MIN_OBS = 120


def ols(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def ols_pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


def gjr_fit(r):
    """r: daily returns in percent. Returns (omega, alpha, gamma, beta). Gaussian QMLE."""
    r = np.asarray(r, float)
    v0 = r.var()

    def nll(th):
        om, a, g, b = th
        if om <= 0 or a < 0 or b < 0 or a + g / 2 + b >= 0.9999 or a + g < 0:
            return 1e10
        s = np.empty(len(r)); s[0] = v0
        for t in range(1, len(r)):
            s[t] = om + (a + g * (r[t - 1] < 0)) * r[t - 1] ** 2 + b * s[t - 1]
        return 0.5 * np.sum(np.log(s) + r ** 2 / s)

    best = None
    for x0 in ([0.02, 0.03, 0.08, 0.90], [0.05, 0.05, 0.10, 0.85]):
        o = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-5, fatol=1e-5))
        if best is None or o.fun < best.fun:
            best = o
    return best.x


def gjr_forecast(params, r, h):
    """Filtered one-step variance path and average h-step forecast for every t (info up to r[t]); r in percent. Initialised at the model's unconditional variance (causal)."""
    om, a, g, b = params
    p = a + g / 2 + b
    sbar = om / (1 - p)
    s_next = np.empty(len(r))
    s = sbar
    for t in range(len(r)):
        s = om + (a + g * (r[t] < 0)) * r[t] ** 2 + b * s
        s_next[t] = s
    k = np.arange(1, h + 1)
    w = (p ** (k - 1)).mean()
    return sbar + w * (s_next - sbar)


def run(X, Y, r, start, end, horizons=(1, 5, 22), models=MODELS):
    """Walk-forward predictions for rows with date in [start, end] (start = warm-up start, may precede the scoring start). Returns {h: DataFrame(model -> pred of y_h)}."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    idx = X.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    ret = (X["f_ret_cc"] * 100.0).to_numpy()
    out = {}
    years = sorted(set(idx[(idx >= start) & (idx <= end)].year))
    rv = r["rv5_ss"].to_numpy(); ew = np.empty(len(rv)); ew[0] = rv[0]
    for t in range(1, len(rv)):
        ew[t] = 0.94 * ew[t - 1] + 0.06 * rv[t]
    for h in horizons:
        yh = Y[f"y_{h}"].to_numpy()
        preds = {m: pd.Series(np.nan, index=idx) for m in models}
        for yr in years:
            test_mask = (idx.year == yr) & (idx >= start) & (idx <= end)
            if not test_mask.any():
                continue
            p0 = int(pos[idx[test_mask][0]])                                     # first test position = refit point
            tr = np.arange(0, p0 - h)                                           # purge: target window t+1..t+h must end before p0
            tr = tr[np.isfinite(yh[tr])]
            Xtr = X.iloc[tr]; ytr = yh[tr]
            te = np.nonzero(test_mask)[0]
            assert tr.max() + h < p0                                            # no training target window reaches the test period
            for m in models:
                if m == "naive":
                    col = {1: "f_lrv_d", 5: "f_lrv_w", 22: "f_lrv_m"}[h]
                    base_tr, base_te = Xtr[col].to_numpy(), X.iloc[te][col].to_numpy()
                    ok = np.isfinite(base_tr); c = float(np.mean(ytr[ok] - base_tr[ok]))
                    preds[m].iloc[te] = base_te + c
                elif m == "ewma":
                    base = np.log(ew)
                    ok = np.isfinite(base[tr]); c = float(np.mean(ytr[ok] - base[tr][ok]))
                    preds[m].iloc[te] = base[te] + c
                elif m == "gjr":
                    th = gjr_fit(ret[:p0][-3000:])                               # returns strictly before the refit date (last ~12 years)
                    f = np.log(np.maximum(gjr_forecast(th, ret, h), 1e-12) / 1e4)  # percent^2 -> decimal variance
                    ok = np.isfinite(f[tr]); c = float(np.mean(ytr[ok] - f[tr][ok]))
                    preds[m].iloc[te] = f[te] + c
                else:
                    cols = {"har": HAR, "harx": FX, "harx_opt": FX + OPT, "ridge": FX, "lgbm": FX, "harx_lgbm": FX}[m]
                    A = Xtr[cols].to_numpy(dtype=float); ok = np.isfinite(A).all(1) & np.isfinite(ytr)
                    if ok.sum() < 300:
                        continue
                    A, yy = A[ok], ytr[ok]
                    Ate = X.iloc[te][cols].to_numpy(dtype=float)
                    good = np.isfinite(Ate).all(1)
                    if m in ("har", "harx", "harx_opt"):
                        p = ols_pred(ols(A, yy), np.nan_to_num(Ate))
                    elif m == "ridge":
                        sc = StandardScaler().fit(A)
                        mdl = RidgeCV(alphas=np.logspace(-2, 4, 25), cv=TimeSeriesSplit(n_splits=5, gap=h)).fit(sc.transform(A), yy)
                        p = mdl.predict(sc.transform(np.nan_to_num(Ate)))
                    elif m == "harx_lgbm":
                        b_ = ols(A, yy)
                        g = lgb.LGBMRegressor(**LGB_PARAMS).fit(A, yy - ols_pred(b_, A))
                        Aet = np.nan_to_num(Ate)
                        p = ols_pred(b_, Aet) + g.predict(Aet)
                    else:
                        p = lgb.LGBMRegressor(**LGB_PARAMS).fit(A, yy).predict(np.nan_to_num(Ate))
                    preds[m].iloc[te] = np.where(good, p, np.nan)
        out[h] = pd.DataFrame(preds)
    return out


def qlike(v, vhat):
    q = v / vhat
    return q - np.log(q) - 1.0


def smear_series(y, pred, h):
    """Past-only smearing: expanding mean of exp(realised log error) over forecasts whose targets ended at least h rows ago."""
    ex = np.exp(y - pred)
    return ex.shift(h).expanding(min_periods=SMEAR_MIN_OBS).mean()


def evaluate(preds, Y, h, score_start, end, models=None):
    """Same rows for every model in `models`: rows in [score_start, end], target window inside the stage, all models have a forecast and a past-only smear.
    Returns model -> (qlike Series, squared log error Series)."""
    P = preds[h]
    y = Y[f"y_{h}"]; ys = Y[f"ys_{h}"]
    idx = P.index
    last_pos = int(np.nonzero(idx <= end)[0].max())
    in_stage = (idx >= score_start) & (idx <= end) & (np.arange(len(idx)) + h <= last_pos)       # target window t+1..t+h must lie inside the stage
    ms = list(models or P.columns)
    sm = {m: smear_series(y, P[m], h) for m in ms}
    sel = in_stage & y.notna().to_numpy()
    for m in ms:
        sel = sel & P[m].notna().to_numpy() & sm[m].notna().to_numpy()
    res = {}
    for m in ms:
        vhat = np.exp(P[m]) * sm[m]
        res[m] = (qlike(ys[sel], vhat[sel]), (y - P[m])[sel] ** 2)
    return res


def dm_test(l1, l2, h):
    """Diebold-Mariano on loss differentials d = l1 - l2: Newey-West long-run variance with lag max(h-1, round(n^(1/3))) and the Harvey-Leybourne-Newbold correction.
    Positive stat => model 2 has lower loss. p-value is two-sided; callers also require the positive sign for a 'model 2 beats model 1' claim."""
    d = (l1 - l2).dropna().to_numpy()
    n = len(d)
    dm = d.mean()
    L = max(h - 1, int(round(n ** (1 / 3))))
    g0 = np.mean((d - dm) ** 2)
    lr = g0 + 2 * sum((1 - k / (L + 1)) * np.mean((d[k:] - dm) * (d[:-k] - dm)) for k in range(1, L + 1))
    se = math.sqrt(max(lr, 1e-18) / n)
    stat = dm / se
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat_c = stat * hln
    from scipy.stats import t as tdist
    p = 2 * (1 - tdist.cdf(abs(stat_c), n - 1))
    return float(stat_c), float(p), float(dm)
