# -*- coding: utf-8 -*-
r"""size10 实盘规则：只做排除、不做优选（预注册见 config/prereg_size10.json）。

规则：
1. 从 size 的 Q5 出发；
2. 排除 Q5 内成交额分位最低 20%（最极端的流动性尾部）；
3. 单行业 ≤2 只；
4. 股价 ≤20 元；
5. 剩余候选随机等权抽 10 只，年度换仓；
6. 成本 55bp（2×5元/2000元 + 5bp 印花税）。

样本外窗口 2024-01 ~ 2026-12，只跑一次，不调规则。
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
OOS = ("2024-01-01", "2026-12-31")
N_HOLD = 10
COST_BP = 55.0
ILLIQ_TAIL = 0.20
MAX_PER_IND = 2
PRICE_CAP = 20.0


def build(root: str) -> pd.DataFrame:
    panel = S.build(os.path.join(root, "data", "raw"))
    ind = pd.read_csv(os.path.join(root, "data", "state", "industry.csv"), dtype={"code": str})
    panel = panel.merge(ind[["code", "ind"]].drop_duplicates("code"), on="code", how="left")
    panel["ind"] = panel["ind"].fillna("未知")
    return S.eligible(panel)


def pick(g: pd.DataFrame, rng) -> list[str]:
    """在一个换仓日从 Q5 里按规则挑 10 只。g 的 index 必须是 code。"""
    x = g.dropna(subset=["f_size", "r_hold", "next_open"]).copy()
    if len(x) < M.MIN_XS:
        return []
    lab = pd.qcut(x["f_size"], 5, labels=False, duplicates="drop")
    if pd.Series(lab).nunique() < 5:
        return []
    q5 = x.loc[lab == 4].copy()
    # 2. 排除成交额最尾 20%
    thr = q5["raw_amount"].quantile(ILLIQ_TAIL)
    q5 = q5[q5["raw_amount"] > thr]
    # 4. 价格上限
    q5 = q5[q5["next_open"] <= PRICE_CAP]
    if q5.empty:
        return []
    # 3. 单行业 ≤2 只
    order = q5.sample(frac=1.0, random_state=int(rng.integers(1e9))).index
    picked, cnt = [], {}
    for code in order:
        ind = q5.at[code, "ind"]
        if cnt.get(ind, 0) >= MAX_PER_IND:
            continue
        picked.append(code)
        cnt[ind] = cnt.get(ind, 0) + 1
        if len(picked) >= N_HOLD:
            break
    return picked


def run(elig: pd.DataFrame, start: str, end: str, seed: int = 7, draws: int = 1) -> dict:
    e = elig[(elig["date"] >= start) & (elig["date"] <= end)]
    dates = sorted(e["date"].unique())
    year_first = {}
    for d in dates:
        year_first.setdefault(pd.Timestamp(d).year, d)
    by_date = {d: g.set_index("code") for d, g in e.groupby("date")}
    # 自检：index 必须是 code 字符串，否则择股结果与持仓取不到交集（会静默变成 0 收益）
    _k = next(iter(by_date))
    assert all(isinstance(c, str) and "." in c for c in list(by_date[_k].index)[:5]), \
        "by_date 的 index 不是 code，择股会失效"
    runs = []
    for k in range(draws):
        rng = np.random.default_rng(seed + k)
        held, rets, sizes = [], [], []
        for d in dates:
            if d == year_first[pd.Timestamp(d).year]:
                held = pick(by_date[d], rng)
                sizes.append(len(held))
            cur = by_date[d]
            hv = [c for c in held if c in cur.index]
            if not hv:
                rets.append(0.0)
                continue
            rets.append(float(cur.loc[hv, "r_hold"].mean()))
        s = pd.Series(rets, index=pd.DatetimeIndex(dates))
        # 年度换仓成本
        yrs = s.index.year
        cost = pd.Series(0.0, index=s.index)
        for y in np.unique(yrs):
            cost.iloc[np.where(yrs == y)[0][0]] = COST_BP / 1e4
        runs.append((s - cost, sizes))
    nets = pd.concat([r[0] for r in runs], axis=1).mean(axis=1)
    per_draw = [{"ann_net": S.ann(r[0]), "sharpe": S.sharpe(r[0])} for r in runs]
    sh = np.array([p["sharpe"] for p in per_draw if p["sharpe"] is not None], dtype=float)
    an = np.array([p["ann_net"] for p in per_draw if p["ann_net"] is not None], dtype=float)
    yr = {}
    for y, sub in nets.groupby(nets.index.year):
        yr[int(y)] = {"ann_net": S.ann(sub), "sharpe": S.sharpe(sub), "days": int(len(sub))}
    pos_years = sum(1 for v in yr.values() if v["ann_net"] is not None and v["ann_net"] > 0)
    return {"days": int(len(nets)), "ann_net": S.ann(nets), "sharpe": S.sharpe(nets),
            "max_dd": round(float((np.cumprod(1 + nets) / np.maximum.accumulate(np.cumprod(1 + nets)) - 1).min()), 4),
            "by_year": yr, "pos_years": pos_years, "total_years": len(yr),
            "draw_dispersion": {"sharpe_median": round(float(np.median(sh)), 3),
                                "sharpe_p10": round(float(np.percentile(sh, 10)), 3),
                                "sharpe_p90": round(float(np.percentile(sh, 90)), 3),
                                "ann_median": round(float(np.median(an)), 4),
                                "ann_p10": round(float(np.percentile(an, 10)), 4),
                                "pct_draws_positive": round(float((an > 0).mean()), 3)},
            "holdings": sorted(set(sum([r[1] for r in runs], [])))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--draws", type=int, default=30)
    a = ap.parse_args()

    elig = build(a.root)
    r = run(elig, OOS[0], OOS[1], draws=a.draws)
    ok = (r["sharpe"] is not None and r["sharpe"] > 0 and r["pos_years"] / r["total_years"] >= 2 / 3)
    out = {"prereg": "config/prereg_size10.json", "window": list(OOS),
           "rule": {"n_hold": N_HOLD, "cost_bp": COST_BP, "illiq_tail": ILLIQ_TAIL,
                    "max_per_ind": MAX_PER_IND, "price_cap": PRICE_CAP,
                    "rebalance": "annual", "draws": a.draws},
           "result": r, "verdict": "PASS" if ok else "FAIL",
           "trap_reference": {"desc": "Q5 里信号最强(=成交额最小)的 10 只",
                              "ann_gross": -0.0904, "ann_net": -0.2112, "max_dd": -0.9941,
                              "note": "已核并非脏数据，是极端流动性陷阱"}}
    print(f"样本外 {OOS[0]} ~ {OOS[1]}：净年化 {r['ann_net']:+.2%} 夏普 {r['sharpe']} "
          f"回撤 {r['max_dd']:.2%} 正年 {r['pos_years']}/{r['total_years']}")
    dd = r["draw_dispersion"]
    print(f"  单次抽样离散度（{a.draws} 次）：夏普中位 {dd['sharpe_median']} "
          f"(p10 {dd['sharpe_p10']} ~ p90 {dd['sharpe_p90']})，为正比例 {dd['pct_draws_positive']:.0%}")
    for y, v in sorted(r["by_year"].items()):
        print(f"  {y}: 净年化 {v['ann_net']:+.2%} 夏普 {v['sharpe']}")
    print(f"判定 {out['verdict']}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "size10_oos.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"已写 {os.path.join(a.out, 'size10_oos.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
