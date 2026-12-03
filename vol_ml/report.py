"""Aggregate staged results into vol_ml/REPORT_v1.0.md (numbers only; interpretation is written by hand around it).
Cross-stage rule: a hypothesis V1..V4 is 'supported' only if its stage verdict is True in BOTH validation and holdout."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "build/vol"
MAIN = ["naive", "ewma", "gjr", "har", "harx", "ridge", "lgbm", "harx_lgbm"]


def load(stage, sym):
    f = B / f"final_{stage}_{sym}.json"
    return json.loads(f.read_text()) if f.exists() else None


def loss_table(res):
    rows = ["| model | " + " | ".join(f"QLIKE h={h}" for h in (1, 5, 22)) + " |", "|---|---|---|---|"]
    for m in MAIN:
        rows.append(f"| {m} | " + " | ".join(f"{res['horizons'][str(h)]['losses'][m]['qlike']:.4f}" for h in (1, 5, 22)) + " |")
    return "\n".join(rows)


def comp_table(res, v):
    rows = ["| h | comparison | improvement % | DM stat | Holm p |", "|---|---|---|---|---|"]
    for h in ("1", "5", "22"):
        for c in res["horizons"][h][v]:
            ph = c.get("p_holm")
            rows.append(f"| {h} | {c['b']} vs {c['a']} | {c['improve_pct']:.2f} | {c['dm_stat']:.2f} | {'n/a' if ph is None else f'{ph:.4f}'} |")
    return "\n".join(rows)


def strat_table(res):
    s = res["strategy"]; rows = ["| strategy | Sharpe (excess) | ann. vol | max DD | avg exposure |", "|---|---|---|---|---|"]
    for k in ("buy_hold", "naive", "har", "harx", "ridge", "harx_lgbm"):
        v = s[k]; rows.append(f"| {k} | {v['sharpe']:.2f} | {v['ann_vol']:.3f} | {v['max_dd']:.3f} | {v.get('avg_exposure', 1.0):.2f} |")
    rows.append("")
    for m, b in s["bootstrap_vs_har"].items():
        rows.append(f"- {m} minus HAR Sharpe: {b['sharpe_diff']:+.3f}, 95% CI [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
    return "\n".join(rows)


def main():
    out = ["# Volatility forecasting: results under protocol v1.0 (auto-generated tables)\n"]
    v, h = load("validation", "SPY"), load("holdout", "SPY")
    for name, res in (("Validation 2018-2021", v), ("Holdout 2022-01..2026-12", h)):
        if res is None:
            out.append(f"## {name}: not run\n"); continue
        out.append(f"## {name} (SPY)\n\nScored rows h=1/5/22: {[res['horizons'][k]['n'] for k in ('1','5','22')]}\n")
        out.append(loss_table(res) + "\n")
        for k in ("V1", "V2", "V3", "V4"):
            out.append(f"**{k}** stage verdict: {res['verdicts'][k]}\n\n" + comp_table(res, k) + "\n")
        out.append("**V5 strategy (exploratory)**\n\n" + strat_table(res) + "\n")
    if v and h:
        out.append("## Cross-stage verdict (both stages required)\n")
        for k in ("V1", "V2"):
            out.append(f"- {k}: validation {v['verdicts'][k]}, holdout {h['verdicts'][k]} => supported: {v['verdicts'][k] and h['verdicts'][k]}")
        for k in ("V3", "V4"):
            both = sorted(set(v['verdicts'][k + '_pairs']) & set(h['verdicts'][k + '_pairs']))
            out.append(f"- {k}: validation pairs {v['verdicts'][k + '_pairs']}, holdout pairs {h['verdicts'][k + '_pairs']} => supported (same model@horizon in both): {bool(both)} {both}")
    rob = []
    for s in ("QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "GLD", "XLF", "XLE", "XLK"):
        rv_, rh = load("validation", s), load("holdout", s)
        if rv_ and rh:
            rob.append((s, {k: (rv_["verdicts"][k], rh["verdicts"][k]) for k in ("V1", "V2", "V3", "V4")}))
    if rob:
        out.append("\n## Robustness ETFs (same frozen code; correlated assets, not independent samples)\n")
        out.append("| symbol | V2 val/hold | V3 val/hold | V4 val/hold |\n|---|---|---|---|")
        for s, d in rob:
            out.append(f"| {s} | {d['V2']} | {d['V3']} | {d['V4']} |")
    (ROOT / "vol_ml/REPORT_v1.0.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)[:3000])


if __name__ == "__main__":
    main()
