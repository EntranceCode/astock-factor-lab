# -*- coding: utf-8 -*-
r"""每年截面的"可交易股票只数"审计：中位 / p05 / 最小 / 最大。

为什么要这个：扩到 2005 之后，2005-2007 年上市公司少，截面宽度会掉；
IC 的 t 值在窄截面上会虚高或虚低，所以必须把"宽度"和"t"一起报，
不能只看 t。这里的口径与 eval/ic.py 完全一致（tradestatus=1、非 ST、上市>=60 日）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--tag", default="xs_width")
    a = ap.parse_args()

    df = M.load(os.path.join(a.root, "data", "raw"))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df["n_obs"] = df.groupby("code").cumcount() + 1
    ok = df[(df["tradestatus"] == 1) & (df["is_st"] == 0) & (df["n_obs"] >= M.MIN_HIST)]

    per_day = ok.groupby("date")["code"].nunique()
    per_day.index = pd.DatetimeIndex(per_day.index)
    yr = per_day.groupby(per_day.index.year)
    tab = pd.DataFrame({
        "days": yr.size(),
        "median": yr.median().round(0).astype(int),
        "p05": yr.quantile(0.05).round(0).astype(int),
        "min": yr.min().astype(int),
        "max": yr.max().astype(int),
        "below_100": yr.apply(lambda s: int((s < M.MIN_XS).sum())),
    })
    tab.index.name = "year"
    print(tab.to_string())

    out = {"root": a.root, "min_xs": M.MIN_XS, "min_hist": M.MIN_HIST,
           "codes": int(df["code"].nunique()),
           "first": str(df["date"].min().date()), "last": str(df["date"].max().date()),
           "years": {int(y): {k: int(v) for k, v in r.items()} for y, r in tab.iterrows()}}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
