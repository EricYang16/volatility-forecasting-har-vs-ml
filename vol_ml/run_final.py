"""One-shot staged evaluation under protocol v1.0.
Usage: python vol_ml/run_final.py validation SPY   |   python vol_ml/run_final.py holdout SPY   (robustness symbols use the same code).
Guards: (1) refuses to run a (stage, symbol) twice (output file exists); (2) verifies the SHA-256 lock (vol_ml/protocol_v1.0.lock) of protocol + code + tests;
(3) holdout needs vol_ml/UNLOCK_VOL_HOLDOUT AND the same symbol's validation output; (4) every run is appended to build/vol/stage_runs.log.
The 'dry' stage (2014-2015, development data) is for debugging only and skips guards (1)-(3).
Pass/fail verdicts for V1-V4 are computed here by fixed rules (no hand judgement afterwards)."""
import sys, json, math, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vol_ml")); sys.path.insert(0, str(ROOT))
import vol_data as vd, vol_models as vm

STAGES = {"dry": ("2014-01-01", "2015-12-31"), "validation": ("2018-01-01", "2021-12-31"), "holdout": ("2022-01-01", "2026-12-01")}
MAIN = ["naive", "ewma", "gjr", "har", "harx", "ridge", "lgbm", "harx_lgbm"]
LOCKED = ["build/vol/rv_daily.parquet", "build/vol/ext/VIXCLS.csv", "build/vol/ext/DTB3.csv", "vol_ml/report.py", "vol_ml/protocol_v1.0.json", "vol_ml/rv_build.py", "vol_ml/vol_data.py", "vol_ml/vol_models.py", "vol_ml/run_final.py", "tests/test_vol_rv.py", "tests/test_vol_data.py"]


def holm(ps):
    k = len(ps); order = np.argsort(ps); adj = np.empty(k); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (k - rank) * ps[i]); adj[i] = min(1.0, run_max)
    return adj


def pair(ev, a, b, h):
    """Does model b beat reference a? improve_pct = 100*(mean QLIKE_a - mean QLIKE_b)/mean QLIKE_a (ratio of means); dm_stat > 0 means b has lower loss."""
    la, lb = ev[a][0], ev[b][0]
    st, p, dm = vm.dm_test(la, lb, h)
    return dict(a=a, b=b, qlike_a=float(la.mean()), qlike_b=float(lb.mean()), improve_pct=float(100 * (la.mean() - lb.mean()) / la.mean()), dm_stat=st, p=p)


def strategy(X, Y, r, preds, score_start, end, target=0.10, models=("naive", "har", "harx", "ridge", "harx_lgbm")):
    """Vol-targeted SPY: weight set at close t from the 22-day variance forecast, earned on session t+1 (close-to-close price return), scale-down only, 1bp per unit turnover,
    remainder in T-bills (FRED DTB3). Sharpe is on excess-over-T-bill returns. All series share one sample (rows where every model has a position)."""
    P = preds[22]
    smear = {m: vm.smear_series(Y["y_22"], P[m], 22) for m in models}
    idx = X.index
    last_pos = int(np.nonzero(idx <= end)[0].max())
    ret_next = X["f_ret_cc"].shift(-1)
    rf_next = vd.load_rf_next(idx)
    c = (X["f_ret_cc"] ** 2).rolling(756, min_periods=250).mean() / r["rv5_ss"].rolling(756, min_periods=250).mean()      # cc-variance / open-close-variance, past only
    ok = (idx >= score_start) & (idx <= end) & (np.arange(len(idx)) + 1 <= last_pos) & ret_next.notna().to_numpy() & rf_next.notna().to_numpy()
    W, PNL = {}, {}
    for m in models:
        vhat = np.exp(P[m]) * smear[m].fillna(1.0) * c
        w = (target / np.sqrt(252 * vhat)).clip(upper=1.0)
        W[m] = w
        PNL[m] = w * ret_next + (1 - w) * rf_next - 0.0001 * w.diff().abs().fillna(0.0)
    D = pd.DataFrame(PNL)
    ok = ok & D.notna().all(axis=1).to_numpy()
    D = D[ok]; rfn = rf_next[ok]; bh = ret_next[ok]
    def stats(x, w=None):
        ex = x - rfn
        cum = (1 + x).cumprod()
        d = dict(sharpe=float(ex.mean() / ex.std() * math.sqrt(252)), ann_ret=float(x.mean() * 252), ann_vol=float(x.std() * math.sqrt(252)), max_dd=float((cum / cum.cummax() - 1).min()))
        if w is not None:
            d.update(avg_exposure=float(w.mean()), turnover_ann=float(w.diff().abs().sum() / len(w) * 252))
        return d
    out = {"n_days": int(len(D)), "buy_hold": stats(bh)}
    for m in models:
        out[m] = stats(D[m], W[m][ok])
    rng = np.random.default_rng(0); n = len(D); b = 20
    boot = {}
    ex = D.sub(rfn, axis=0).to_numpy(); names = list(D.columns); j0 = names.index("har")
    for m in models:
        if m == "har":
            continue
        j = names.index(m); reps = []
        for _ in range(1000):
            starts = rng.integers(0, n - b + 1, size=n // b + 1)
            ii = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            a_, h_ = ex[ii, j], ex[ii, j0]
            reps.append(a_.mean() / a_.std(ddof=1) * math.sqrt(252) - h_.mean() / h_.std(ddof=1) * math.sqrt(252))
        boot[m] = dict(sharpe_diff=float(out[m]["sharpe"] - out["har"]["sharpe"]), ci95=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))])
    out["bootstrap_vs_har"] = boot
    return out


def verdicts(res):
    """Fixed pass rules for one stage. V3/V4 also store the passing (model, horizon) pairs: the cross-stage claim needs the SAME model and horizon to pass in both stages (report.py)."""
    H = res["horizons"]
    v = {}
    v["V1"] = all(c["improve_pct"] > 0 and c["dm_stat"] > 0 and c["p_holm"] < 0.05 for h in ("1", "5") for c in H[h]["V1"])
    v["V2"] = all(H[h]["V2"][0]["improve_pct"] >= 5 and H[h]["V2"][0]["dm_stat"] > 0 and H[h]["V2"][0]["p_holm"] < 0.05 for h in ("1", "5"))
    for k in ("V3", "V4"):
        v[k + "_pairs"] = sorted(f"{c['b']}@h{h}" for h in ("1", "5", "22") for c in H[h][k] if c["improve_pct"] >= 2 and c["dm_stat"] > 0 and c["p_holm"] < 0.05)
        v[k] = len(v[k + "_pairs"]) > 0
    return v


def main():
    stage, sym = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "SPY")
    score_start, end = (pd.Timestamp(x) for x in STAGES[stage])
    outf = ROOT / f"build/vol/final_{stage}_{sym}.json"
    code_hash = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in LOCKED}
    if stage != "dry":
        if outf.exists():
            sys.exit(f"{outf.name} exists: one-shot stage already run")
        lock = json.loads((ROOT / "vol_ml/protocol_v1.0.lock").read_text())
        bad = [f for f in LOCKED if lock.get(f) != code_hash[f]]
        if bad:
            sys.exit(f"lock mismatch (protocol/code changed after freezing): {bad}")
        if stage == "holdout":
            if not (ROOT / "vol_ml/UNLOCK_VOL_HOLDOUT").exists():
                sys.exit("holdout locked")
            if not (ROOT / f"build/vol/final_validation_{sym}.json").exists():
                sys.exit("validation for this symbol has not been run")
    with open(ROOT / "build/vol/stage_runs.log", "a") as lf:
        lf.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {stage} {sym} start {code_hash['vol_ml/vol_models.py'][:12]}\n")
    X, Y, r = vd.build(sym)
    warm = max(X.index[0], score_start - pd.DateOffset(years=1))
    preds = vm.run(X, Y, r, warm, end)
    res = {"stage": stage, "symbol": sym, "score_start": str(score_start.date()), "end": str(end.date()), "horizons": {}}
    for h in (1, 5, 22):
        ev = vm.evaluate(preds, Y, h, score_start, end, models=MAIN)
        info = {"n": int(len(ev["har"][0])), "losses": {m: dict(qlike=float(ev[m][0].mean()), mse_log=float(ev[m][1].mean())) for m in MAIN}}
        info["V1"] = [pair(ev, b, "har", h) for b in ("naive", "ewma", "gjr")]            # reference b (benchmark), model har
        info["V2"] = [pair(ev, "har", "harx", h)]
        info["V3"] = [pair(ev, "harx", b, h) for b in ("ridge", "lgbm", "harx_lgbm")]
        evo = vm.evaluate(preds, Y, h, score_start, end, models=["harx", "harx_opt"])
        info["V4_n"] = int(len(evo["harx"][0]))
        info["V4"] = [pair(evo, "harx", "harx_opt", h)] if info["V4_n"] > 100 else []
        res["horizons"][str(h)] = info
    fam = {"V1": ("1", "5"), "V2": ("1", "5"), "V3": ("1", "5", "22"), "V4": ("1", "5", "22")}
    for v, hs in fam.items():
        items = [(h, i) for h in hs for i in range(len(res["horizons"][h][v]))]
        if items:
            adj = holm(np.array([res["horizons"][h][v][i]["p"] for h, i in items]))
            for (h, i), a in zip(items, adj):
                res["horizons"][h][v][i]["p_holm"] = float(a)
    for h in res["horizons"]:                                                             # V1/V2 are not tested at h=22 (protocol): mark as not part of the family
        for v in ("V1", "V2"):
            for c in res["horizons"][h][v]:
                c.setdefault("p_holm", None)
    res["verdicts"] = verdicts(res)
    res["strategy"] = strategy(X, Y, r, preds, score_start, end)
    res["code_hash"] = {f: h[:16] for f, h in code_hash.items()}
    json.dump(res, open(outf, "w"), indent=1)
    pd.to_pickle(preds, ROOT / f"build/vol/final_preds_{stage}_{sym}.pkl")
    print("saved", outf.name, res["verdicts"])
    for h in ("1", "5", "22"):
        print(h, {m: round(res["horizons"][h]["losses"][m]["qlike"], 4) for m in MAIN})


if __name__ == "__main__":
    main()
