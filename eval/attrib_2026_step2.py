# -*- coding: utf-8 -*-
r"""第二步归因：只做假设①（小盘 beta）与②（流动性溢价挤压）。

预注册：config/prereg_attrib2026_step2.json（先落盘再跑）。
口径与第一步严格一致：ext2005root / 130 只 / 截到 12-04 / MIN_XS=100 不动。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import size_decomp as S  # noqa: E402
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext2005root")
COST_BP = 20.0
MIN_DAYS = 100
CUT = 1204


def in_window(dates):
    return (dates.dt.month * 100 + dates.dt.day) <= CUT


def yearly_ret(d, col="gross"):
    out = {}
    for y, sub in d.groupby(d.index.year):
        if len(sub) < MIN_DAYS:
            continue
        out[int(y)] = round(float(np.prod(1 + sub[col].to_numpy()) - 1), 6)
    return out


def main() -> int:
    json.load(open(os.path.join(ROOT, "config", "prereg_attrib2026_step2.json"), encoding="utf-8"))
    panel = S.build(os.path.join(EXT, "data", "raw"))
    elig = S.eligible(panel)
    e = elig[in_window(elig["date"])]
    print(f"可成交 {len(e):,} 行 / {e['code'].nunique()} 只", flush=True)

    # ---- 逐日：五组等权毛收益 + 全样本等权（市场代理）+ Q5 成交额分位 ----
    rows = []
    for d, g in e.groupby("date"):
        x = g[["f_size", "code", "r_hold", "raw_amount"]].dropna(subset=["f_size", "r_hold"])
        if len(x) < M.MIN_XS:
            continue
        lab = pd.qcut(x["f_size"], 5, labels=False, duplicates="drop")
        if lab.nunique() < 5:
            continue
        rec = {"date": d, "market": float(x["r_hold"].mean()), "n_all": len(x)}
        for q in range(5):
            sub = x.loc[lab == q]
            rec[f"q{q}"] = float(sub["r_hold"].mean()) if len(sub) else np.nan
            rec[f"n{q}"] = len(sub)
        q5 = x.loc[lab == 4]
        # Q5 各股成交额在当日全样本中的分位，取中位
        rec["q5_amt_pct"] = float(
            np.median([(x["raw_amount"] < a).mean() for a in q5["raw_amount"].to_numpy()])
        )
        rows.append(rec)
    d = pd.DataFrame(rows).set_index("date").sort_index()
    # lab 0 = 成交额最大（Q1），lab 4 = 成交额最小（Q5）
    d["ls"] = d["q4"] - d["q0"]
    d["excess"] = d["q4"] - d["market"]
    d["year"] = d.index.year
    print(f"逐日记录 {len(d):,} 日", flush=True)

    yr = {}
    for y, sub in d.groupby("year"):
        if len(sub) < MIN_DAYS:
            continue
        # 单调性：组序号 1..5 对应 成交额最大→最小，与该组当日毛收益的 Spearman。
        # 符号约定（按预注册括号里的本意）：正值 = 成交额越小收益越高，即 size 方向成立。
        grp_mean = np.array([sub[f"q{q}"].mean() for q in range(5)])
        rho = spearmanr(np.arange(1, 6), grp_mean).statistic
        yr[int(y)] = {
            "days": int(len(sub)),
            "market": round(float(np.prod(1 + sub["market"]) - 1), 6),
            "q1": round(float(np.prod(1 + sub["q0"]) - 1), 6),
            "q5_gross": round(float(np.prod(1 + sub["q4"]) - 1), 6),
            "ls": round(float(np.prod(1 + sub["ls"]) - 1), 6),
            "excess": round(float(np.prod(1 + sub["excess"]) - 1), 6),
            "q5_amt_pct": round(float(sub["q5_amt_pct"].mean()), 4),
            "mono_strength": round(float(rho), 4) if rho == rho else None,
            "q5_n": int(round(float(sub["n4"].mean()))),
        }

    # Q5 净收益（20bp），与第一步同口径引用/重算
    q5d = S.q5_daily(e, "f_size", cost_bp=COST_BP)
    net26 = round(float(np.prod(1 + q5d.loc[q5d.index.year == 2026, "net"].to_numpy()) - 1), 6)

    y26 = yr[2026]
    # ---- ① beta ----
    beta_share = (abs(y26["market"]) / abs(net26)) if (y26["market"] < 0 and net26 < 0) else None
    h1 = {
        "q5_net_2026": net26, "q5_gross_2026": y26["q5_gross"],
        "q1_gross_2026": y26["q1"], "market_gross_2026": y26["market"],
        "ls_q5_minus_q1_2026": y26["ls"], "excess_q5_vs_market_2026": y26["excess"],
        "beta_share": round(beta_share, 4) if beta_share is not None else None,
        "cond_market_negative": bool(y26["market"] < 0),
        "cond_share_ge_70pct": bool(beta_share is not None and beta_share >= 0.70),
        "cond_ls_positive": bool(y26["ls"] > 0),
    }
    h1["supported"] = bool(h1["cond_market_negative"] and h1["cond_share_ge_70pct"] and h1["cond_ls_positive"])

    # ---- ② 流动性溢价 ----
    pct_chg = (y26["q5_amt_pct"] / yr[2025]["q5_amt_pct"] - 1) if yr[2025]["q5_amt_pct"] else None
    ref = [yr[y]["mono_strength"] for y in range(2021, 2026) if yr.get(y, {}).get("mono_strength") is not None]
    mono_ref = round(float(np.mean(ref)), 4) if ref else None
    h2 = {
        "q5_amt_pct_2025": yr[2025]["q5_amt_pct"], "q5_amt_pct_2026": y26["q5_amt_pct"],
        "pct_change": round(pct_chg, 4) if pct_chg is not None else None,
        "mono_strength_2026": y26["mono_strength"], "mono_ref_2021_2025": mono_ref,
        "mono_ratio": round(y26["mono_strength"] / mono_ref, 4) if (mono_ref and y26["mono_strength"] is not None) else None,
        "cond_amt_pct_up_20": bool(pct_chg is not None and pct_chg > 0.20),
        "cond_mono_below_half": bool(mono_ref and y26["mono_strength"] is not None and y26["mono_strength"] < 0.5 * mono_ref),
    }
    h2["supported"] = bool(h2["cond_amt_pct_up_20"] or h2["cond_mono_below_half"])

    # ---- 结论 ----
    if h1["supported"] and h2["supported"]:
        verdict = "H2_FIRST"
        label = "②优先：溢价被挤压，时间站对立面"
    elif h2["supported"]:
        verdict = "H2_ONLY"
        label = "②成立：因子在衰减，不投钱、不进环2"
    elif h1["supported"]:
        verdict = "H1_ONLY"
        label = "①成立：市场不好，不是因子坏了"
    else:
        verdict = "NEITHER"
        label = "未知：两条假设都不成立，不做第三因猜测"

    res = {"prereg": "config/prereg_attrib2026_step2.json", "by_year": yr,
           "hypothesis_1": h1, "hypothesis_2": h2,
           "verdict": verdict, "label": label,
           "t_caveat": "t 由逐日 IC 的 mean/std × sqrt(有效日) 得出，5 日前瞻、相邻日重叠，高估；只可同窗口横向比"}
    p = os.path.join(ROOT, "reports", "attrib_2026_step2.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== ① beta ===")
    for k in ("q5_net_2026", "q5_gross_2026", "q1_gross_2026", "market_gross_2026",
              "ls_q5_minus_q1_2026", "excess_q5_vs_market_2026", "beta_share"):
        print(f"  {k}: {h1[k]}")
    print(f"  判据 {[h1['cond_market_negative'], h1['cond_share_ge_70pct'], h1['cond_ls_positive']]} → 成立={h1['supported']}")
    print("\n=== ② 流动性 ===")
    for k in ("q5_amt_pct_2025", "q5_amt_pct_2026", "pct_change", "mono_strength_2026",
              "mono_ref_2021_2025", "mono_ratio"):
        print(f"  {k}: {h2[k]}")
    print(f"  判据 {[h2['cond_amt_pct_up_20'], h2['cond_mono_below_half']]} → 成立={h2['supported']}")
    print(f"\n结论：{verdict} / {label}")
    print(f"已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
