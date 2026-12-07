# -*- coding: utf-8 -*-
r"""2 万本金版本的子组合：Q5 里拿 N 只，年度换仓，真实小资金成本。

为什么不用"取 Q5 里信号最强的 N 只"：实测那 10 只（最极端低流动性）毛年化 −9.04%、
最大回撤 −99.4%，是流动性陷阱，不是因子的代表。真正要回答的是
"从 Q5 里随便拿 N 只、一年换一次，能不能接近 Q5 全组合的收益"，
所以这里做 100 次随机抽样给分布，同时给"按价格最便宜选 N 只"（2 万账户会被迫这么做）。

口径：
- 每年第一个交易日，从当日 Q5 里抽 N 只（或取最便宜 N 只），等权。
- 持有到下一个年度换仓日；期间等权（每天再平衡到等权），
  成本只在换仓日按换手计，用真实成本 bp = 2×5元/单只金额 + 5bp 印花税。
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
import size_decomp as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def effective_bp(capital: float, n: int) -> float:
    return 2 * 5.0 / (capital / n) * 1e4 + 5.0


def prep(elig: pd.DataFrame) -> dict:
    """逐日 Q5 成员：code / 信号 / 实际股价 / 当日收益。"""
    out = {}
    for d, g in elig.groupby("date"):
        x = g[["f_size", "code", "r_hold", "next_open"]].dropna(subset=["f_size", "r_hold"])
        if len(x) < M.MIN_XS:
            continue
        try:
            lab = pd.qcut(x["f_size"], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < 5:
            continue
        sub = x.loc[lab == 4]
        out[d] = sub.set_index("code")[["r_hold", "next_open"]]
    return out


def backtest(q5: dict, n_hold: int, cost_bp: float, pick: str, seed: int = 0) -> pd.Series:
    dates = sorted(q5)
    year_first = {}
    for d in dates:
        year_first.setdefault(d.year, d)
    rng = np.random.default_rng(seed)
    held: list[str] = []
    nets = []
    for d in dates:
        cur = q5[d]
        if d == year_first[d.year] or not any(c in cur.index for c in held):
            pool = cur.index.to_numpy()
            if pick == "cheap":
                held = list(cur["next_open"].nsmallest(min(n_hold, len(cur))).index)
            else:
                k = min(n_hold, len(pool))
                held = list(rng.choice(pool, size=k, replace=False))
        hv = [c for c in held if c in cur.index]
        if not hv:
            nets.append(0.0)
            continue
        nets.append(float(cur.loc[hv, "r_hold"].mean()))
    s = pd.Series(nets, index=pd.DatetimeIndex(dates))
    # 成本：每年换仓一次，换手 1.0，按成本 bp 计
    yrs = s.index.year
    chg = pd.Series(0.0, index=s.index)
    for y in np.unique(yrs):
        chg[yrs == y] = chg[yrs == y].to_numpy()
        chg.iloc[np.where(yrs == y)[0][0]] = 1.0 * cost_bp / 1e4
    return s - chg


def stats_of(s: pd.Series) -> dict:
    return {"ann_net": S.ann(s), "sharpe": S.sharpe(s),
            "max_dd": round(float((np.cumprod(1 + s) / np.maximum.accumulate(np.cumprod(1 + s)) - 1).min()), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--capital", type=float, default=20000)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()

    panel = S.build(os.path.join(a.root, "data", "raw"))
    elig = S.eligible(panel)
    q5 = prep(elig)
    print(f"Q5 可用日 {len(q5)}，平均成员 {int(np.mean([len(v) for v in q5.values()]))} 只", flush=True)

    out = {"capital": a.capital, "draws": a.draws,
           "benchmark": {"n_hold": 179, "cost_bp": 20.0, "ann_net": 0.1555, "sharpe": 0.623},
           "tiers": {}}
    for n in (10, 20, 30):
        bp = effective_bp(a.capital, n)
        runs = [stats_of(backtest(q5, n, bp, "rand", seed=1000 + i)) for i in range(a.draws)]
        ann = np.array([r["ann_net"] for r in runs], dtype=float)
        shp = np.array([r["sharpe"] for r in runs if r["sharpe"] is not None], dtype=float)
        cheap = stats_of(backtest(q5, n, bp, "cheap"))
        rec = {
            "n_hold": n, "cost_bp": round(bp, 1),
            "random": {"ann_net_median": round(float(np.median(ann)), 4),
                       "ann_net_p10": round(float(np.percentile(ann, 10)), 4),
                       "ann_net_p90": round(float(np.percentile(ann, 90)), 4),
                       "sharpe_median": round(float(np.median(shp)), 3),
                       "sharpe_p10": round(float(np.percentile(shp, 10)), 3),
                       "sharpe_p90": round(float(np.percentile(shp, 90)), 3),
                       "pct_positive": round(float((ann > 0).mean()), 3)},
            "cheapest": cheap,
        }
        out["tiers"][str(n)] = rec
        print(f"N={n:2d} 成本 {bp:.0f}bp | 随机{ a.draws}次: 净年化中位 {rec['random']['ann_net_median']:+.2%} "
              f"(p10 {rec['random']['ann_net_p10']:+.2%} ~ p90 {rec['random']['ann_net_p90']:+.2%}) "
              f"夏普中位 {rec['random']['sharpe_median']} 为正概率 {rec['random']['pct_positive']:.0%}")
        print(f"        最低价 {n} 只: 净年化 {cheap['ann_net']:+.2%} 夏普 {cheap['sharpe']}")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sub_portfolio.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {os.path.join(a.out, 'sub_portfolio.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
