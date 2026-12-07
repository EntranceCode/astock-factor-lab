# -*- coding: utf-8 -*-
r"""探 2005-2014 覆盖：字段是否齐、复权是否可用、失败率多少、速度多快。

只取 12 只票、2005-01-01~2014-12-31，目的是决定难点 4 值不值得启动全量。
"""
from __future__ import annotations

import sys
import time

import pandas as pd
import baostock as bs

sys.stdout.reconfigure(encoding="utf-8")

CODES = ["sh.600000", "sh.600036", "sh.600519", "sh.600887", "sz.000001",
         "sz.000002", "sz.000063", "sz.000651", "sz.000858", "sh.601398",
         "sh.600028", "sz.000725"]
FIELDS = ("date,code,open,high,low,close,preclose,volume,amount,"
          "turn,tradestatus,pctChg,isST")


def q(code: str, start: str, end: str, flag: str):
    rs = bs.query_history_k_data_plus(code, FIELDS, start_date=start, end_date=end,
                                      frequency="d", adjustflag=flag)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields), rs.error_code, rs.error_msg


def main() -> int:
    bs.login()
    t0 = time.time()
    ok = fail = 0
    recs = []
    for c in CODES:
        raw, ec, em = q(c, "2005-01-01", "2014-12-31", "3")
        if raw.empty:
            fail += 1
            recs.append({"code": c, "rows": 0, "err": f"{ec}/{em}"})
            continue
        hfq, ec2, _ = q(c, "2005-01-01", "2014-12-31", "1")
        m = raw.merge(hfq[["date", "close"]].rename(columns={"close": "hfq"}), on="date",
                      how="left")
        ratio = pd.to_numeric(m["hfq"], errors="coerce") / pd.to_numeric(m["close"], errors="coerce")
        neg = int((ratio.pct_change() < -1e-6).sum())
        recs.append({
            "code": c, "rows": len(raw), "first": raw["date"].iloc[0], "last": raw["date"].iloc[-1],
            "hfq_nan": int(ratio.isna().sum()), "ratio_first": round(float(ratio.dropna().iloc[0]), 4),
            "ratio_last": round(float(ratio.dropna().iloc[-1]), 4), "neg_jump": neg,
            "amount_nonnull": round(float(pd.to_numeric(m["amount"], errors="coerce").notna().mean()), 4),
            "turn_nonnull": round(float(pd.to_numeric(m["turn"], errors="coerce").notna().mean()), 4),
            "isST_set": sorted(set(m["isST"].dropna())),
        })
        ok += 1
    bs.logout()
    df = pd.DataFrame(recs)
    print(df.to_string(index=False))
    print(f"\n成功 {ok} / 失败 {fail} / 耗时 {time.time()-t0:.1f}s")
    print(f"2005-2014 总行 {int(df['rows'].sum())}；hfq 缺失行 {int(df['hfq_nan'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
