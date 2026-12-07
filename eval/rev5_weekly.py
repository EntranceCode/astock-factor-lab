# -*- coding: utf-8 -*-
r"""rev5 周频假设检验（预注册见 config/prereg_rev5_weekly.json）。

一致性要求：口径必须与 eval/bt.py 相同，只改"频率"这一个变量。
- 信号：每周最后一个交易日 T 收盘算 rev5（纯历史，已过因果审计）。
- 成交：T 之后第一个交易日开盘买入；持到下一周信号日之后的第一个交易日开盘卖出。
- 可成交：T 日 tradestatus=1 非 ST 上市>=60 日；入场日未封涨停。
- 成本：20bp 双边，按换手计。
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
ANN = 242
WEEKS = 50


def week_ends(dates: pd.Series) -> list:
    """每个 ISO 周最后一个交易日。"""
    s = pd.Series(pd.to_datetime(dates).unique()).sort_values()
    key = s.dt.isocalendar().year.astype(str) + "-" + s.dt.isocalendar().week.astype(str).str.zfill(2)
    return list(s.groupby(key).max())


def build(raw_dir: str) -> pd.DataFrame:
    df = M.load(raw_dir, None)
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
            "tradestatus": g["tradestatus"], "is_st": g["is_st"],
            "n_obs": np.arange(1, len(g) + 1),
            "next_open": g["open"].shift(-1),
            "next_limit_up": g["limit_up"].shift(-1),
            "next_tradestatus": g["tradestatus"].shift(-1),
            "next_is_st": g["is_st"].shift(-1),
        })
        p["next_adj_open"] = p["adj_open"].shift(-1)
        p["f_rev5"] = M.FACTOR_RECIPE["rev5"](adj, ret1, g["turn"], g["amount"])
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--cost-bp", type=float, default=20.0)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()

    panel = build(os.path.join(a.root, "data", "raw"))
    # 可成交：信号日可交易 + 次日可入场
    panel = panel[(panel["tradestatus"] == 1) & (panel["is_st"] == 0) & (panel["n_obs"] >= M.MIN_HIST)]
    panel = panel[(panel["next_tradestatus"] == 1) & (panel["next_is_st"] == 0)]
    panel = panel[panel["next_adj_open"].notna()]
    panel = panel[~((panel["next_open"] >= panel["next_limit_up"] - 1e-9) & panel["next_limit_up"].notna())]

    we = week_ends(panel["date"])
    print(f"周数 {len(we)}，首个周信号 {we[0].date()}，最后 {we[-1].date()}", flush=True)

    by_date = {d: g for d, g in panel.groupby("date")}
    all_dates = np.array(sorted(panel["date"].unique()))

    prev, rows = {}, []
    for i in range(len(we) - 1):
        d, d_next = we[i], we[i + 1]
        if d not in by_date or d_next not in by_date:
            continue
        # 入场日：d 之后第一个交易日；出场日：d_next 之后第一个交易日
        pos = np.searchsorted(all_dates, np.datetime64(d), side="right")
        if pos >= len(all_dates):
            continue
        entry_day = pd.Timestamp(all_dates[pos])
        pos2 = np.searchsorted(all_dates, np.datetime64(d_next), side="right")
        if pos2 >= len(all_dates):
            continue
        exit_day = pd.Timestamp(all_dates[pos2])

        g = by_date[d][["code", "f_rev5", "adj_open"]].dropna()
        g = g.set_index("code")
        e = by_date[entry_day].set_index("code")["adj_open"]
        x = by_date[exit_day].set_index("code")["adj_open"]
        common = g.index.intersection(e.index).intersection(x.index)
        if len(common) < M.MIN_XS:
            continue
        sig = g.loc[common, "f_rev5"]
        ret = x.loc[common] / e.loc[common] - 1.0
        try:
            lab = pd.qcut(sig, 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < 5:
            continue
        sub = ret[lab == 4]
        cur = {c: 1.0 / len(sub) for c in sub.index}
        turn = B.turnover_series(prev, cur)
        prev = cur
        ic = float(sig.corr(ret, method="spearman"))
        rows.append({"signal_day": d, "entry": entry_day, "exit": exit_day,
                     "gross": float(sub.mean()), "turn": turn,
                     "cost": turn * a.cost_bp / 1e4, "ic": ic,
                     "n": len(sub), "xs": int(len(common))})
    d = pd.DataFrame(rows).set_index("signal_day")
    d["net"] = d["gross"] - d["cost"]
    print(f"有效周 {len(d)}，平均截面 {d['xs'].median():.0f} 只", flush=True)

    def perf(s):
        n = len(s)
        a1 = float(np.prod(1 + s.to_numpy()) ** (WEEKS / n) - 1)
        sd = float(s.std(ddof=1))
        return round(a1, 6), (round(float(s.mean() / sd * np.sqrt(WEEKS)), 3) if sd > 0 else None)

    ann_g, sh_g = perf(d["gross"])
    ann_n, sh_n = perf(d["net"])
    turn_ann = round(float(d["turn"].mean()) * WEEKS, 2)
    cost_total = float(d["cost"].sum())
    gross_total = float(d["gross"].sum())
    share = round(cost_total / gross_total, 4) if gross_total else None

    # IC 的 t 与逐年同号
    ic = d["ic"].dropna()
    t_ic = float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if ic.std(ddof=1) > 0 else None
    yr_ic = ic.groupby(ic.index.year).mean()
    pos = sum(1 for v in yr_ic if v > 0)
    neg = sum(1 for v in yr_ic if v < 0)
    same = max(pos, neg)
    yearly = {}
    for y, s in d["net"].groupby(d.index.year):
        an, sh = perf(s)
        yearly[int(y)] = {"net_ann": an, "sharpe": sh, "weeks": int(len(s))}

    out = {
        "prereg": "config/prereg_rev5_weekly.json",
        "weeks": int(len(d)), "first": str(d.index.min().date()), "last": str(d.index.max().date()),
        "xs_median": int(d["xs"].median()),
        "ann_gross": ann_g, "ann_net": ann_n, "sharpe_gross": sh_g, "sharpe_net": sh_n,
        "ann_turnover": turn_ann, "cost_share_of_gross": share,
        "ic_mean": round(float(ic.mean()), 4), "ic_t": round(t_ic, 2) if t_ic else None,
        "ic_same_sign_years": same, "ic_years": len(yr_ic),
        "by_year": yearly,
        "criteria": {"t_crit_m5": 2.576, "same_sign_min": "10/12", "net_sharpe": ">0"},
        "verdict": {
            "t_ok": bool(t_ic is not None and abs(t_ic) >= 2.576),
            "same_sign_ok": bool(same >= 10),
            "sharpe_ok": bool(sh_n is not None and sh_n > 0),
        },
        "daily_benchmark": {"ann_turnover": 166.8, "cost_share_of_gross": 1.551,
                            "ann_net_at_20bp": -0.1287, "sharpe_net": -0.60},
    }
    out["verdict"]["pass"] = all(out["verdict"].values())

    print(f"\n周频 rev5：毛年化 {ann_g:+.2%}  净年化 {ann_n:+.2%}")
    print(f"  年换手 {turn_ann:.1f}（日频 166.8）  成本占毛利 {share:.1%}（日频 155.1%）")
    print(f"  净夏普 {sh_n}（日频 −0.60）  IC {out['ic_mean']} t {out['ic_t']}")
    print(f"  同号年 {same}/{len(yr_ic)}  verdict={out['verdict']}")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rev5_weekly.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {os.path.join(a.out, 'rev5_weekly.json')}")
    return 0


def selfcheck() -> int:
    ok = True

    def chk(n, c, e=""):
        nonlocal ok
        ok = ok and bool(c)
        print(f"  [{'PASS' if c else 'FAIL'}] {n}{('  ' + e) if e else ''}")

    # a. 每周只有一个信号日，且周数 ≈ 年数 × 52 的 95% 以内
    dates = pd.Series(pd.bdate_range("2020-01-01", "2021-12-31"))
    we = week_ends(dates)
    keys = dates.dt.isocalendar().year.astype(str) + "-" + dates.dt.isocalendar().week.astype(str)
    chk("a. 周信号日唯一", len(we) == len(set(we)), f"{len(we)} 个")
    chk("b. 周数≈104（两年）", 100 <= len(we) <= 106, f"{len(we)}")
    # c. 信号日必须是所在周最后一个交易日
    s = pd.Series(pd.to_datetime(we))
    k2 = s.dt.isocalendar().year.astype(str) + "-" + s.dt.isocalendar().week.astype(str)
    chk("c. 每个 ISO 周一个信号日", k2.is_unique, f"{k2.nunique()}")
    # d. 换手在经济上界内
    t = B.turnover_series({"A": 1.0}, {"B": 1.0})
    chk("d. 全换仓换手=1", abs(t - 1.0) < 1e-12, f"{t:.4f}")
    print("自检全部通过" if ok else "自检未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
