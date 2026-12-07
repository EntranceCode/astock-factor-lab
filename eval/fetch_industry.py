# -*- coding: utf-8 -*-
r"""抓 baostock 行业分类（证监会一级）并存成本地映射。

注意：该接口只给**当前**快照，没有历史变更日期。用它回填历史属于前视，
偏差方向见 config/prereg_industry_neutral.json 的 known_bias（会让中性化结果偏好看）。
退市股的 industry 为空字符串，单独标成「未知」并计数。
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "state", "industry.csv")


def main() -> int:
    import baostock as bs
    r = bs.login()
    if r.error_code != "0":
        print("login FAIL", r.error_msg)
        return 2
    rs = bs.query_stock_industry()
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    df = pd.DataFrame(rows, columns=rs.fields)
    df["industry"] = df["industry"].fillna("").astype(str).str.strip()
    df["ind"] = df["industry"].where(df["industry"] != "", "未知")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df[["updateDate", "code", "code_name", "industry", "ind"]].to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"行 {len(df)}，唯一行业 {df['ind'].nunique()}，未知 {int((df['ind'] == '未知').sum())}")
    print(df["ind"].value_counts().head(8).to_string())
    print(f"已写 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
