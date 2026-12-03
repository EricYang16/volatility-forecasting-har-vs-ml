"""Development-stage run (walk-forward, scored 2006-01..2017-12, SPY), amended engine v1.1. Output build/vol/dev_SPY.json."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vol_ml")); sys.path.insert(0, str(ROOT))
import vol_data as vd, vol_models as vm

sym = sys.argv[1] if len(sys.argv) > 1 else "SPY"
X, Y, r = vd.build(sym)
score_start, end = pd.Timestamp("2006-01-01"), pd.Timestamp("2017-12-31")
warm = max(X.index[0], pd.Timestamp("2005-01-01"))
preds = vm.run(X, Y, r, warm, end)
out = {}
for h in (1, 5, 22):
    ms = [m for m in vm.MODELS if m != "harx_opt"]
    ev = vm.evaluate(preds, Y, h, score_start, end, models=ms)
    rowsd = {m: {"qlike": float(ev[m][0].mean()), "mse_log": float(ev[m][1].mean()), "n": int(len(ev[m][0]))} for m in ev}
    for m in ev:
        if m != "har":
            st, p, dm = vm.dm_test(ev["har"][0], ev[m][0], h)
            rowsd[m].update(dm_vs_har_stat=st, dm_vs_har_p=p)          # positive stat: m better than HAR
    evo = vm.evaluate(preds, Y, h, score_start, end, models=["harx", "harx_opt"])
    rowsd["harx_opt_vs_harx_sample"] = {"n": int(len(evo["harx"][0])), "qlike_harx": float(evo["harx"][0].mean()), "qlike_harx_opt": float(evo["harx_opt"][0].mean())}
    out[h] = rowsd
    print(h, {m: round(v["qlike"], 4) for m, v in rowsd.items() if "qlike" in v}, rowsd["harx_opt_vs_harx_sample"])
json.dump(out, open(ROOT / f"build/vol/dev_{sym}_v1_1.json", "w"), indent=1)
pd.to_pickle(preds, ROOT / f"build/vol/dev_preds_{sym}_v1_1.pkl")
