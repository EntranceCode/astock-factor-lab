# -*- coding: utf-8 -*-
r"""同一批票、同一套公式，比较"12 年窗口"与"20 年窗口"的 IC 稳定性。

为什么要这么比：扩到 2005 之后样本区间变了，如果直接拿 200 只的 20 年结果去比
1,000 只的 12 年结果，差异可能来自"票变了"而不是"年数变了"。所以这里固定
**同一批票**，只切换窗口，看 t 与逐年同号性是否维持。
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
WINDOWS = {"12y": ("2015-01-01", "2026-12-31"), "20y": ("2005-01-01", "2026-12-31")}


def agg(year_ic: pd.Series) -> dict:
    """把逐日 IC 折成 t：t = mean(IC)/std(IC) × sqrt(有效日数)。"""
    s = year_ic.dropna()
    if len(s) < 2 or s.std(ddof=1) == 0:
        return {"days": int(len(s)), "ic": None, "t": None}
    t = float(s.mean() / s.std(ddof=1) * np.sqrt(len(s)))
    return {"days": int(len(s)), "ic": round(float(s.mean()), 4), "t": round(t, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--factors", default="rev5,mom20,vol20,turn20,size")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()
    factors = [x.strip() for x in a.factors.split(",") if x.strip()]

    df = M.load(os.path.join(a.root, "data", "raw"))
    feat = M.build_features(df, M.load_bad_returns(a.root))
    print(f"特征 {len(feat):,} 行 / {feat['code'].nunique()} 只", flush=True)

    out = {"root": a.root, "codes": int(feat["code"].nunique()),
           "windows": {k: list(v) for k, v in WINDOWS.items()}, "factors": {}}
    for f in factors:
        ic = M.daily_ic(feat, f)
        ic.index = pd.DatetimeIndex(ic.index)
        rec = {"by_window": {}, "by_year": {}}
        yr_all = ic.groupby(ic.index.year).mean()
        for wname, (s, e) in WINDOWS.items():
            sub = ic[(ic.index >= s) & (ic.index <= e)]
            a1 = agg(sub)
            yr = sub.groupby(sub.index.year).mean()
            pos, neg = int((yr > 0).sum()), int((yr < 0).sum())
            same = max(pos, neg)
            ok = (a1["ic"] is not None and abs(a1["ic"]) >= M.IC_FLOOR
                  and a1["t"] is not None and abs(a1["t"]) >= M.T_CRIT and same >= 10)
            rec["by_window"][wname] = {**a1, "same_sign_years": same, "years": int(len(yr)),
                                       "verdict": "PASS" if ok else "FAIL"}
        for y, s in yr_all.items():
            rec["by_year"][int(y)] = {"ic": round(float(s), 4)}
        out["factors"][f] = rec
        for wname in WINDOWS:
            r = rec["by_window"][wname]
            print(f"{f:7s} {wname}: IC {r['ic']} t {r['t']} days {r['days']} "
                  f"同号年 {r['same_sign_years']}/{r['years']} {r['verdict']}")

    # 截面宽度：每年"可交易只数"的中位，与 t 一起看
    ok = feat[(feat["tradestatus"] == 1) & (feat["is_st"] == 0) & (feat["n_obs"] >= M.MIN_HIST)]
    per_day = ok.groupby("date")["code"].nunique()
    per_day.index = pd.DatetimeIndex(per_day.index)
    width = per_day.groupby(per_day.index.year).median().round(0).astype(int)
    for f in factors:
        for y in out["factors"][f]["by_year"]:
            out["factors"][f]["by_year"][y]["xs_median"] = int(width.get(y, 0))
    out["xs_width_by_year"] = {int(y): int(v) for y, v in width.items()}

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "ext_compare.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
