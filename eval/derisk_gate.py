# -*- coding: utf-8 -*-
r"""前置闸门：size10 与 vol20-10 的收益序列相关性。

预注册：config/prereg_derisk.json（先落盘）。
规则同 prereg_size10：Q5 → 排除成交额最尾 20% → 单行业≤2 → 股价≤20 → 随机 10 只 → 年度换仓 → 55bp。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402
import size_decomp as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext2005root")
START, END = "2024-01-01", "2026-12-04"
COST_BP = 55.0


def load():
    panel = S.build(os.path.join(EXT, "data", "raw"))
    ind = pd.read_csv(os.path.join(ROOT, "data", "state", "industry.csv"), dtype={"code": str})
    panel = panel.merge(ind[["code", "ind"]].drop_duplicates("code"), on="code", how="left")
    panel["ind"] = panel["ind"].fillna("未知")
    return S.eligible(panel)


def pick(g, rng, col, n_hold=10, illiq_tail=0.20, max_ind=2, price_cap=20.0):
    x = g.dropna(subset=[col, "r_hold", "next_open"]).copy()
    if len(x) < M.MIN_XS:
        return []
    lab = pd.qcut(x[col], 5, labels=False, duplicates="drop")
    if pd.Series(lab).nunique() < 5:
        return []
    q5 = x.loc[lab == 4].copy()
    thr = q5["raw_amount"].quantile(illiq_tail)
    q5 = q5[q5["raw_amount"] > thr]
    q5 = q5[q5["next_open"] <= price_cap]
    if q5.empty:
        return []
    order = q5.sample(frac=1.0, random_state=int(rng.integers(1e9))).index
    out, cnt = [], {}
    for code in order:
        k = q5.at[code, "ind"]
        if cnt.get(k, 0) >= max_ind:
            continue
        out.append(code)
        cnt[k] = cnt.get(k, 0) + 1
        if len(out) >= n_hold:
            break
    return out


def series_by_draw(elig, col, draws, seed=7):
    e = elig[(elig["date"] >= START) & (elig["date"] <= END)]
    dates = sorted(e["date"].unique())
    yf = {}
    for d in dates:
        yf.setdefault(pd.Timestamp(d).year, d)
    by_date = {d: g.set_index("code") for d, g in e.groupby("date")}
    k0 = next(iter(by_date))
    assert all(isinstance(c, str) and "." in c for c in list(by_date[k0].index)[:5])
    out = []
    for k in range(draws):
        rng = np.random.default_rng(seed + k)
        held, rets = [], []
        for d in dates:
            if d == yf[pd.Timestamp(d).year]:
                held = pick(by_date[d], rng, col)
            cur = by_date[d]
            hv = [c for c in held if c in cur.index]
            rets.append(float(cur.loc[hv, "r_hold"].mean()) if hv else 0.0)
        s = pd.Series(rets, index=pd.DatetimeIndex(dates))
        cost = pd.Series(0.0, index=s.index)
        yrs = s.index.year
        for y in np.unique(yrs):
            cost.iloc[np.where(yrs == y)[0][0]] = COST_BP / 1e4
        out.append(s - cost)
    return out


def main() -> int:
    json.load(open(os.path.join(ROOT, "config", "prereg_derisk.json"), encoding="utf-8"))
    elig = load()
    draws = 100
    a = series_by_draw(elig, "f_size", draws)
    b = series_by_draw(elig, "f_vol20", draws)

    rhos = [float(a[k].corr(b[k])) for k in range(draws)]
    A = pd.concat(a, axis=1).mean(axis=1)
    B = pd.concat(b, axis=1).mean(axis=1)

    def m(s):
        return s.groupby([s.index.year, s.index.month]).apply(lambda x: float(np.prod(1 + x) - 1))

    am, bm = m(A), m(B)
    med = float(np.median(rhos))
    gate = "否决双因子合并" if med >= 0.5 else ("留环2候选标签（本轮不做）" if med < 0.3 else "边际不足、性价比低")

    # 等权双组合的理论夏普（同波动假设下）
    s1, s2 = S.sharpe(A), S.sharpe(B)
    sr_comb = (s1 + s2) / np.sqrt(2 + 2 * med)

    res = {"prereg": "config/prereg_derisk.json", "window": [START, END], "draws": draws,
           "cost_bp": COST_BP,
           "daily_rho": {"median": round(med, 4), "p10": round(float(np.percentile(rhos, 10)), 4),
                         "p90": round(float(np.percentile(rhos, 90)), 4),
                         "mean": round(float(np.mean(rhos)), 4)},
           "monthly_rho": round(float(am.corr(bm)), 4), "monthly_n": int(len(am)),
           "by_year_rho": {int(y): round(float(am[am.index.get_level_values(0) == y].corr(
               bm[bm.index.get_level_values(0) == y])), 4) for y in [2024, 2025, 2026]},
           "sharpe_size10": s1, "sharpe_vol20_10": s2, "sr_combined_theory": round(float(sr_comb), 3),
           "gate_verdict": gate}
    p = os.path.join(ROOT, "reports", "derisk_gate.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"窗口 {START} ~ {END}，{len(A)} 日，{draws} 次抽样")
    print(f"日收益相关：中位 {med:.3f}（p10 {res['daily_rho']['p10']:.3f} ~ p90 {res['daily_rho']['p90']:.3f}）")
    print(f"月度相关 {res['monthly_rho']:.3f}（{len(am)} 个月）；年度 {res['by_year_rho']}")
    print(f"夏普 size10 {s1} / vol20-10 {s2} → 等权合并理论夏普 {res['sr_combined_theory']}")
    print(f"闸门：{gate}")
    print(f"已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
