# -*- coding: utf-8 -*-
r"""扩样本复核：208 只（基线）vs 1,000 只 的 IC 对照 + 簇修正后的多重检验。

只读两份 ic_probe.json，不重算 IC——保证两个样本走的是完全相同的代码路径
（基线用 --codes-file 从同一仓库切出，已逐位复现原始 208 只结果）。

用法：
  & $py "$root\eval\compare.py" --baseline "$root\reports\baseline208\ic_probe.json"
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 簇修正后的 m -> 双侧临界（α=0.05/m）
M_GRID = (5, 4, 3, 2)


def tcrit(m: int) -> float:
    return float(stats.norm.ppf(1 - 0.05 / m / 2))


def judge_at(yearly: dict, m: int, ic_floor=0.02, same_min=10) -> dict:
    y = pd.Series({int(k): v for k, v in yearly.items() if v is not None}, dtype=float).dropna()
    if y.empty:
        return {"mean": None, "t": None, "same": 0, "years": 0, "ok": False}
    mean = float(y.mean())
    sd = float(y.std(ddof=1)) if len(y) > 1 else 0.0
    t = float(mean / sd * np.sqrt(len(y))) if sd > 0 else 0.0
    sign = 1 if mean >= 0 else -1
    same = int((np.sign(y) == sign).sum())
    ok = abs(mean) >= ic_floor and same >= same_min and abs(t) >= tcrit(m)
    return {"mean": mean, "t": t, "same": same, "years": int(len(y)), "ok": bool(ok)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join(ROOT, "reports", "baseline208", "ic_probe.json"))
    ap.add_argument("--current", default=os.path.join(ROOT, "reports", "ic_probe.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()

    B = json.load(open(a.baseline, encoding="utf-8"))
    C = json.load(open(a.current, encoding="utf-8"))
    facs = list(C["factors"].keys())

    rows = []
    for f in facs:
        yb, yc = B["yearly_ic"][f], C["yearly_ic"][f]
        rb, rc = B["factors"][f], C["factors"][f]
        rec = {"factor": f,
               "n208_mean": yb and rb["mean"], "n208_t": rb["t"], "n208_same": rb["same_sign"],
               "n1000_mean": rc["mean"], "n1000_t": rc["t"], "n1000_same": rc["same_sign"],
               "d_mean": (None if (rb["mean"] is None or rc["mean"] is None)
                          else round(rc["mean"] - rb["mean"], 5)),
               "d_t": (None if (rb["t"] is None or rc["t"] is None)
                       else round(rc["t"] - rb["t"], 2))}
        for m in M_GRID:
            rec[f"ok_m{m}"] = judge_at(yc, m)["ok"]
        rec["ok_m5_base"] = rb["selected"]
        rows.append(rec)
    tab = pd.DataFrame(rows)

    # 逐年差值
    years = sorted({int(y) for f in facs for y in C["yearly_ic"][f]})
    dy = {}
    for f in facs:
        dy[f] = {}
        for y in years:
            vb, vc = B["yearly_ic"][f].get(str(y)), C["yearly_ic"][f].get(str(y))
            dy[f][y] = (None if (vb is None or vc is None) else round(vc - vb, 4))

    # 样本侧统计
    stat = {
        "baseline": {"codes": B["codes"], "rows": B["rows"], "date_min": B["date_min"],
                     "date_max": B["date_max"]},
        "current": {"codes": C["codes"], "rows": C["rows"], "date_min": C["date_min"],
                    "date_max": C["date_max"]},
    }
    for k in ("baseline", "current"):
        stat[k]["ic_days"] = {f: (B if k == "baseline" else C)["factors"][f]["ic_days"] for f in facs}
    stat["t_crit"] = {m: round(tcrit(m), 3) for m in M_GRID}

    out = {"generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
           "sample": stat, "t_crit_by_m": stat["t_crit"],
           "table": tab.to_dict(orient="records"), "yearly_delta": dy,
           "ic_days": {"baseline": {f: B["factors"][f]["ic_days"] for f in facs},
                       "current": {f: C["factors"][f]["ic_days"] for f in facs}}}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ic_compare.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    def fm(v, d=4):
        return "—" if v is None else f"{v:+.{d}f}"

    def ft(v):
        return "—" if v is None else f"{v:.2f}"

    md = ["# 扩样本复核：208 只 vs 1,000 只", "",
          f"基线 {B['codes']} 只 / {B['rows']:,} 行；扩样本 {C['codes']} 只 / {C['rows']:,} 行；"
          f"窗口 {C['date_min']} ~ {C['date_max']}", "",
          "## IC 对照（同一代码路径、同一判据）", "",
          "| 因子 | 208只 均值IC | 208只 t | 208只 同号 | 1,000只 均值IC | 1,000只 t | 1,000只 同号 | Δ均值IC | Δt |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['factor']} | {fm(r['n208_mean'])} | {ft(r['n208_t'])} | {r['n208_same']} "
                  f"| {fm(r['n1000_mean'])} | {ft(r['n1000_t'])} | {r['n1000_same']} "
                  f"| {fm(r['d_mean'])} | {fm(r['d_t'], 2)} |")
    md += ["", "## 多重检验阈值随簇数变化", "",
           "| m（独立簇数） | 双侧临界 |t| | " + " | ".join(facs) + " | 通过数 |",
           "|---|---|---|---|---|---|---|---|"]
    for m in M_GRID:
        cells = " | ".join("过" if r[f"ok_m{m}"] else "**不过**" for r in rows)
        n_ok = sum(1 for r in rows if r[f"ok_m{m}"])
        md.append(f"| {m} | {tcrit(m):.3f} | {cells} | {n_ok}/{len(rows)} |")
    md += ["", "## 逐年 IC 变化（1,000 只 − 208 只）", "",
           "| 因子 | " + " | ".join(str(y) for y in years) + " |",
           "|" + "---|" * (len(years) + 1)]
    for f in facs:
        md.append(f"| {f} | " + " | ".join(fm(dy[f][y], 4) if dy[f][y] is not None else "—"
                                           for y in years) + " |")
    with open(os.path.join(a.out, "ic_compare.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n已写 {a.out}\\ic_compare.json 与 .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
