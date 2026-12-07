# -*- coding: utf-8 -*-
r"""样本核算：raw -> 特征表 每一步掉了多少、日截面到底多少只。

只做统计，不改任何数据。用于执行记录里"采集失败率/剔除票数/有效截面"三项。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCK = r"^(sh\.(60|68)|sz\.(00|30))\d{4}$"


def main() -> int:
    files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "year=*", "part-*.parquet")))
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    raw_rows, raw_codes = len(df), df["code"].nunique()
    stock = df[df["code"].str.match(STOCK)]
    bad = M.load_bad_returns(ROOT)

    feat = M.build_features(M.load(os.path.join(ROOT, "data", "raw")), bad)

    # 逐项归因（各自命中计数，互有重叠，不相加）
    s = stock.sort_values(["code", "date"]).copy()
    s["n_obs"] = s.groupby("code").cumcount() + 1
    s["next_close"] = s.groupby("code")["close"].shift(-1)
    s["next_limit_up"] = s.groupby("code")["limit_up"].shift(-1)
    m_susp = s["tradestatus"] != 1
    m_st = s["is_st"] == 1
    m_young = s["n_obs"] < M.MIN_HIST
    m_limit = (s["next_close"] >= s["next_limit_up"] - 1e-9) & s["next_limit_up"].notna()

    xs = feat.groupby("date").size()
    rec = {
        "raw_rows": int(raw_rows),
        "raw_codes": int(raw_codes),
        "stock_rows": int(len(stock)),
        "stock_codes": int(stock["code"].nunique()),
        "index_rows_dropped": int(raw_rows - len(stock)),
        "feature_rows": int(len(feat)),
        "feature_codes": int(feat["code"].nunique()),
        "drop_share": round(1 - len(feat) / len(stock), 4),
        "attrib_rows": {"停牌或非交易": int(m_susp.sum()), "ST": int(m_st.sum()),
                        "上市不足60日": int(m_young.sum()), "次日涨停买不进": int(m_limit.sum())},
        "xs": {"min": int(xs.min()), "p05": int(xs.quantile(0.05)), "median": int(xs.median()),
               "mean": round(float(xs.mean()), 1), "max": int(xs.max()), "days": int(len(xs))},
        "codes_below_minxs": int((feat.groupby("code").size() == 0).sum()),
        "per_code_rows": {"min": int(feat.groupby("code").size().min()),
                          "median": int(feat.groupby("code").size().median()),
                          "max": int(feat.groupby("code").size().max())},
    }
    fails = (json.load(open(os.path.join(ROOT, "data", "state", "fail_list.json"), encoding="utf-8"))
             if os.path.exists(os.path.join(ROOT, "data", "state", "fail_list.json")) else {})
    rec["failed_codes"] = {k: v for k, v in fails.items()}
    rec["failed_is_index"] = sum(1 for k in fails if not pd.Series([k]).str.match(STOCK).iloc[0])

    out = os.path.join(ROOT, "reports", "sample_stats.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    for k, v in rec.items():
        print(f"{k}: {v}")
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
