# -*- coding: utf-8 -*-
r"""环1 分层回测：T 日收盘出信号、T+1 开盘成交、持 1 日。

为什么要这一层：IC 有值不等于能赚钱。IC 用 t→t+5 的复权收盘收益，是"纸上"口径；
这里换成可成交口径（次日开盘买、隔日开盘卖），并扣双边成本，看净收益还剩多少。

口径写死（不允许事后改）：
- 信号：T 日收盘算因子（纯历史，已过 lookahead_audit）。
- 成交：T+1 开盘买、T+2 开盘卖。当日收盘成交一律不算。
- 可成交：T 日 tradestatus=1、非 ST、上市>=60 日；T+1 必须 tradestatus=1、非 ST、
  且开盘价未封在涨停（open < limit_up）；T+2 也必须能卖（tradestatus=1）。
- 分位：每日按因子值 qcut 五组，等权。
- 成本：cost_bp 为**双边合计**（round-trip），按当日换手率计：cost_t = turnover_t × cost_bp/1e4。
- 换手：turnover_t = 0.5 × Σ|w_t − w_{t-1}|（等权，逐票对齐）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = 242
COSTS = (0, 10, 20, 30)


def build_panel(raw_dir: str, codes: list[str] | None) -> pd.DataFrame:
    df = M.load(raw_dir, codes)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    parts = []
    for code, g in df.groupby("code", sort=False):
        g = g.reset_index(drop=True)
        adj = g["adj"]
        ret1 = adj.pct_change(fill_method=None)
        p = pd.DataFrame({
            "code": code, "date": g["date"],
            "adj_open": g["open"] * g["adj_ratio"],
            "open": g["open"], "limit_up": g["limit_up"],
            "tradestatus": g["tradestatus"], "is_st": g["is_st"],
            "n_obs": np.arange(1, len(g) + 1),
            "next_tradestatus": g["tradestatus"].shift(-1),
            "next_is_st": g["is_st"].shift(-1),
            "next_open": g["open"].shift(-1),
            "next_limit_up": g["limit_up"].shift(-1),
            "next2_tradestatus": g["tradestatus"].shift(-2),
        })
        p["adj_open"] = g["open"] * g["adj_ratio"]
        p["next_adj_open"] = p["adj_open"].shift(-1)
        p["next2_adj_open"] = p["adj_open"].shift(-2)
        for name, fn in M.FACTOR_RECIPE.items():
            p[f"f_{name}"] = fn(adj, ret1, g["turn"], g["amount"])
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def eligible(panel: pd.DataFrame) -> pd.DataFrame:
    m = (
        (panel["tradestatus"] == 1) & (panel["is_st"] == 0) & (panel["n_obs"] >= M.MIN_HIST)
        & (panel["next_tradestatus"] == 1) & (panel["next_is_st"] == 0)
        & panel["next_adj_open"].notna() & panel["next2_adj_open"].notna()
        & (panel["next2_tradestatus"] == 1)
        # 次日开盘即封涨停 -> 买不进
        & ~((panel["next_open"] >= panel["next_limit_up"] - 1e-9)
            & panel["next_limit_up"].notna())
    )
    out = panel[m].copy()
    out["r_hold"] = out["next2_adj_open"] / out["next_adj_open"] - 1.0
    return out[out["r_hold"].notna()]


def turnover_series(prev_w: dict, cur_w: dict) -> float:
    keys = set(prev_w) | set(cur_w)
    return 0.5 * sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def weights(codes: list[str]) -> dict:
    if not codes:
        return {}
    w = 1.0 / len(codes)
    return {c: w for c in codes}


def perf(net: pd.Series, gross: pd.Series, cost: pd.Series, turn: pd.Series) -> dict:
    n = len(net)
    if n == 0:
        return {}
    ann_g = float(np.prod(1 + gross.fillna(0).to_numpy()) ** (ANN / n) - 1)
    ann_n = float(np.prod(1 + net.fillna(0).to_numpy()) ** (ANN / n) - 1)
    sd = float(net.std(ddof=1))
    sharpe = float(net.mean() / sd * np.sqrt(ANN)) if sd > 0 else 0.0
    tot_cost = float(cost.sum())
    tot_gross = float(gross.sum())
    return {"days": n, "ann_gross": round(ann_g, 6), "ann_net": round(ann_n, 6),
            "ann_turnover": round(float(turn.mean()) * ANN, 2),
            "cost_total": round(tot_cost, 6), "gross_total": round(tot_gross, 6),
            "cost_share_of_gross": (round(tot_cost / tot_gross, 4) if tot_gross not in (0,) else None),
            "net_sharpe": round(sharpe, 3),
            "max_drawdown_net": round(float((np.cumprod(1 + net.fillna(0)) /
                                             np.maximum.accumulate(np.cumprod(1 + net.fillna(0))) - 1).min()), 4)}


def run_backtest(elig: pd.DataFrame, factor: str, n_q: int = 5) -> dict:
    col = f"f_{factor}"
    res_q = {q: [] for q in range(n_q)}
    dates, ls_ret, q_ret = [], [], {q: [] for q in range(n_q)}
    prev_q = {q: {} for q in range(n_q)}
    turn_q = {q: [] for q in range(n_q)}
    for d, g in elig.groupby("date"):
        x = g[[col, "code", "r_hold"]].dropna()
        if len(x) < M.MIN_XS:
            continue
        try:
            lab = pd.qcut(x[col], n_q, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < n_q:
            continue
        dates.append(d)
        for q in range(n_q):
            sub = x.loc[lab == q]
            q_ret[q].append(float(sub["r_hold"].mean()))
            cur = weights(list(sub["code"]))
            turn_q[q].append(turnover_series(prev_q[q], cur))
            prev_q[q] = cur
    if not dates:
        return {}
    idx = pd.DatetimeIndex(dates)
    out = {"factor": factor, "quintiles": {}, "costs": {}}
    for q in range(n_q):
        s = pd.Series(q_ret[q], index=idx)
        out["quintiles"][f"Q{q+1}"] = {"ann_gross": round(float(np.prod(1 + s) ** (ANN / len(s)) - 1), 6),
                                       "ann_mean": round(float(s.mean()) * ANN, 6)}
    # 多空：Q5 - Q1
    ls = pd.Series(q_ret[n_q - 1], index=idx) - pd.Series(q_ret[0], index=idx)
    # 多空换手 = 两条腿换手之和
    turn_ls = pd.Series(turn_q[n_q - 1], index=idx) + pd.Series(turn_q[0], index=idx)
    # 纯多头 Q5（更接近实际可执行）
    lo = pd.Series(q_ret[n_q - 1], index=idx)
    turn_lo = pd.Series(turn_q[n_q - 1], index=idx)
    for bp in COSTS:
        cost_ls = turn_ls * bp / 1e4
        out["costs"][str(bp)] = {
            "long_short": perf(ls - cost_ls, ls, cost_ls, turn_ls),
            "long_only_q5": perf(lo - turn_lo * bp / 1e4, lo, turn_lo * bp / 1e4, turn_lo),
        }
    out["ls_gross_sharpe"] = round(float(ls.mean() / ls.std(ddof=1) * np.sqrt(ANN)), 3) \
        if ls.std(ddof=1) > 0 else None
    return out


def selfcheck() -> int:
    """回测器的自检：所有用例都用合成数据，不碰真实面板，秒级完成。"""
    ok = True

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + extra) if extra else ''}")

    # a. 换手口径：完全不动 = 0；换掉一半 = 0.5；全部换掉 = 1.0
    t0 = turnover_series({"A": .5, "B": .5}, {"A": .5, "B": .5})
    t1 = turnover_series({"A": .5, "B": .5}, {"A": .5, "C": .5})
    t2 = turnover_series({"A": 1.0}, {"B": 1.0})
    chk("a.换手：仓位不动=0", abs(t0) < 1e-12, f"实测 {t0:.4f}")
    chk("b.换手：换一半=0.5", abs(t1 - 0.5) < 1e-12, f"实测 {t1:.4f}")
    chk("c.换手：全换=1.0", abs(t2 - 1.0) < 1e-12, f"实测 {t2:.4f}")

    # d. perf：0 成本时净=毛；有成本时净<毛，且 cost_share 自洽
    rs = pd.Series(np.random.default_rng(7).normal(0.001, 0.01, 500))
    turn = pd.Series(np.full(500, 0.5))
    p0 = perf(rs, rs, pd.Series(np.zeros(500)), turn)
    cost = turn * 20 / 1e4
    p20 = perf(rs - cost, rs, cost, turn)
    chk("d.0成本：净年化=毛年化", abs(p0["ann_net"] - p0["ann_gross"]) < 1e-9,
        f"{p0['ann_net']:.4%} vs {p0['ann_gross']:.4%}")
    chk("e.有成本：净<毛", p20["ann_net"] < p20["ann_gross"])
    chk("f.成本占毛利=成本合计/毛收益合计",
        abs(p20["cost_share_of_gross"] - round(float(cost.sum()) / float(rs.sum()), 4)) < 1e-9,
        f"{p20['cost_share_of_gross']:.4f}")

    # g. 可成交过滤：涨停买不进/ST/新股/次日停牌 必须被剔除，正常行必须留下
    base = {"code": ["ok", "limit", "st", "new", "halt2"], "date": pd.to_datetime(["2020-01-02"] * 5),
            "tradestatus": 1, "is_st": [0, 0, 1, 0, 0], "n_obs": [100, 100, 100, 59, 100],
            "next_tradestatus": 1, "next_is_st": 0,
            "next_adj_open": [10.0] * 5, "next2_adj_open": [10.2] * 5,
            "next2_tradestatus": [1, 1, 1, 1, 0],
            "next_open": [10.0, 11.0, 10.0, 10.0, 10.0],
            "next_limit_up": [11.0, 11.0, 11.0, 11.0, 11.0]}
    e = eligible(pd.DataFrame(base))
    chk("g.可成交过滤：只剩正常行", set(e["code"]) == {"ok"}, f"留下 {sorted(set(e['code']))}")
    chk("h.r_hold = T+2 开盘 / T+1 开盘 - 1", abs(float(e["r_hold"].iloc[0]) - 0.02) < 1e-12,
        f"实测 {float(e['r_hold'].iloc[0]):.6f}")

    print("自检全部通过" if ok else "自检未通过")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--factors", default="rev5,vol20,size")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    factors = [x.strip() for x in a.factors.split(",") if x.strip()]

    panel = build_panel(os.path.join(a.root, "data", "raw"), None)
    elig = eligible(panel)
    print(f"可成交样本 {len(elig):,} 行 / {elig['code'].nunique()} 只 / "
          f"{elig['date'].min().date()} ~ {elig['date'].max().date()}")
    xs = elig.groupby("date").size()
    print(f"日截面中位 {int(xs.median())} 只，可用日 {len(xs)}")

    out = {"generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
           "rows_eligible": int(len(elig)), "codes": int(elig["code"].nunique()),
           "days": int(len(xs)), "xs_median": int(xs.median()),
           "cost_definition": "cost_bp 为双边合计，按 turnover 计",
           "execution": "T 收盘信号 / T+1 开盘买 / T+2 开盘卖",
           "results": {}}
    for f in factors:
        r = run_backtest(elig, f)
        out["results"][f] = r
        if r:
            print(f"\n{f}: 毛年化(Q5-Q1) {r['costs']['0']['long_short']['ann_gross']:.2%} "
                  f"年换手 {r['costs']['0']['long_short']['ann_turnover']:.1f} "
                  f"净夏普@20bp {r['costs']['20']['long_short']['net_sharpe']}")
            for bp in COSTS:
                p = r["costs"][str(bp)]["long_short"]
                print(f"    {bp:2d}bp: 净年化 {p['ann_net']:+.2%} 成本占毛利 "
                      f"{p['cost_share_of_gross']:.1%} 净夏普 {p['net_sharpe']:+.2f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "backtest.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"\n已写 {a.out}\\backtest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
