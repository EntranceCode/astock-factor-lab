# -*- coding: utf-8 -*-
r"""近 3 年单独口径复核：2023-01 ~ 2026-12 上，size / vol20 / rev5 各自还能不能赚钱。

为什么要单算：20 年均值会掩盖衰减。rev5 的逐年 IC 已实测从 2009 年 0.1431 掉到 2023 年 0.0129；
size 也有 2017 −19.0%、2018 −28.5%、2026 −7.3%。所以必须直接回答：
近 3 年里，扣 20bp 后还有几个因子净夏普 >0。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt as B  # noqa: E402
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = ("2023-01-01", "2026-12-31")
COST_BP = 20.0


def q5_daily(elig: pd.DataFrame, col: str, cost_bp: float) -> pd.DataFrame:
    rows, prev = [], {}
    for d, g in elig.groupby("date"):
        x = g[[col, "code", "r_hold"]].dropna()
        if len(x) < M.MIN_XS:
            continue
        try:
            lab = pd.qcut(x[col], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < 5:
            continue
        sub = x.loc[lab == 4]
        cur = {c: 1.0 / len(sub) for c in sub["code"]}
        turn = B.turnover_series(prev, cur)
        prev = cur
        rows.append({"date": d, "gross": float(sub["r_hold"].mean()), "turn": turn})
    s = pd.DataFrame(rows).set_index("date")
    s["net"] = s["gross"] - s["turn"] * cost_bp / 1e4
    return s


def stats(s: pd.Series) -> dict:
    n = len(s)
    if n == 0:
        return {}
    ann = float(np.prod(1 + s.to_numpy()) ** (242 / n) - 1)
    sd = float(s.std(ddof=1))
    return {"ann": round(ann, 6), "sharpe": (round(float(s.mean() / sd * np.sqrt(242)), 3) if sd > 0 else None),
            "days": int(n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--factors", default="size,vol20,rev5")
    a = ap.parse_args()

    panel = B.build_panel(os.path.join(a.root, "data", "raw"), None)
    panel["date"] = pd.to_datetime(panel["date"])
    elig = B.eligible(panel)
    out = {"window": list(WIN), "cost_bp": COST_BP, "factors": {},
           "baseline_full_period": {"size": {"ann_net": 0.1555, "sharpe": 0.623},
                                    "vol20": {"ann_net": 0.1042, "sharpe": 0.55},
                                    "rev5": {"ann_net": -0.1287, "sharpe": -0.60}}}
    for f in [x.strip() for x in a.factors.split(",")]:
        d = q5_daily(elig, f"f_{f}", COST_BP)
        sub = d[(d.index >= WIN[0]) & (d.index <= WIN[1])]
        rec = {"gross": stats(sub["gross"]), "net": stats(sub["net"]),
               "ann_turnover": round(float(sub["turn"].mean()) * 242, 1),
               "by_year": {}}
        for y, s in sub["net"].groupby(sub.index.year):
            rec["by_year"][int(y)] = stats(s)
        out["factors"][f] = rec
        print(f"{f:6s} 毛年化 {rec['gross']['ann']:+.2%} 净年化 {rec['net']['ann']:+.2%} "
              f"净夏普 {rec['net']['sharpe']} 换手 {rec['ann_turnover']}")

    alive = [f for f, r in out["factors"].items()
             if r["net"]["sharpe"] is not None and r["net"]["sharpe"] > 0]
    out["alive_count"] = len(alive)
    out["alive"] = alive
    out["t_caveat"] = ("t 值由「逐日 IC 的 mean/std × √有效日」算出，IC 用 5 日前瞻收益、相邻日重叠，"
                       "t 被高估；只能同窗口横向比，不能当绝对显著性。")
    print(f"\n近 3 年净夏普>0 的因子：{len(alive)}/{len(out['factors'])} → {alive}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "recent3.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"已写 {os.path.join(a.out, 'recent3.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
