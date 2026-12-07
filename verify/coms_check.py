# -*- coding: utf-8 -*-
r"""环0 · 涨跌停价重建自检（只读调用）。

判据：越界率必须为 0。若 > 0.5%，说明板块比例判错，按手册 §9 处理。

用法:
    & "D:\vscode\A股量化系统设计\.venv\Scripts\python.exe" "D:\vscode\A股量化系统设计\verify\coms_check.py"
"""
from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import baostock as bs

SAMPLES = ["sh.600000", "sz.000001", "sh.601318", "sz.002594", "sh.603259",
           "sz.000651", "sz.300750", "sz.300059", "sh.688981", "sh.600027"]
START, END = "2024-01-01", "2026-12-04"
FIELDS = "date,code,high,low,close,preclose,pctChg,isST"


def ratio_for(code: str, is_st: bool) -> float:
    n = code.split(".")[1]
    if n[:3] in ("688", "689"):
        return 0.20
    if n[:3] in ("300", "301", "302"):
        return 0.20
    return 0.05 if is_st else 0.10


def main() -> int:
    lg = bs.login()
    if lg.error_code != "0":
        print(f"登录失败: {lg.error_msg}")
        return 2

    total = over_up = over_dn = hit_up = exact_up = hit_dn = exact_dn = 0
    print(f"{'code':<12}{'rows':>6}{'越涨停':>8}{'越跌停':>8}{'触涨停':>8}{'精确':>6}{'触跌停':>8}{'精确':>6}")
    for c in SAMPLES:
        rs = bs.query_history_k_data_plus(c, FIELDS, start_date=START, end_date=END,
                                         frequency="d", adjustflag="3")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        d = pd.DataFrame(rows, columns=rs.fields)
        if len(d) == 0:
            print(f"{c:<12}   空  error_code={rs.error_code} {rs.error_msg}")
            try:
                bs.logout(); bs.login()
            except Exception:  # noqa: BLE001
                pass
            continue
        for col in ("high", "low", "preclose", "pctChg"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d["is_st"] = pd.to_numeric(d["isST"], errors="coerce").fillna(0).astype(int)
        r = d.apply(lambda x: ratio_for(c, x["is_st"] == 1), axis=1)
        up = (d["preclose"] * (1 + r)).round(2)
        dn = (d["preclose"] * (1 - r)).round(2)
        v_up = int((d["high"] > up + 0.011).sum())
        v_dn = int((d["low"] < dn - 0.011).sum())
        hu = int((d["high"].round(2) >= up - 1e-9).sum())
        eu = int((d["high"].round(2) == up).sum())
        hd = int((d["low"].round(2) <= dn + 1e-9).sum())
        ed = int((d["low"].round(2) == dn).sum())
        total += len(d); over_up += v_up; over_dn += v_dn
        hit_up += hu; exact_up += eu; hit_dn += hd; exact_dn += ed
        print(f"{c:<12}{len(d):>6}{v_up:>8}{v_dn:>8}{hu:>8}{eu:>6}{hd:>8}{ed:>6}")

    bs.logout()
    print(f"\n合计: rows={total} 越涨停={over_up} 越跌停={over_dn} "
          f"触涨停={hit_up}(精确={exact_up}) 触跌停={hit_dn}(精确={exact_dn})")
    rate = (over_up + over_dn) / max(total, 1)
    print(f"越界率 = {rate:.4%}")
    print("PASS：越界率 0，可进第 2 天" if rate == 0 else
          ("PASS(可接受)" if rate <= 0.005 else "FAIL：比例判错，按手册 §9 处理"))
    return 0 if rate <= 0.005 else 1


if __name__ == "__main__":
    raise SystemExit(main())
