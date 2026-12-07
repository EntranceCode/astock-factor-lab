# -*- coding: utf-8 -*-
r"""环0 · 第1天 字段核验（只读调用，不落盘、不改任何项目文件）。

用法:
    & "D:\vscode\A股量化系统设计\.venv\Scripts\python.exe" "D:\vscode\A股量化系统设计\verify\field_probe.py"

判定: 六个必检项全部打 [PASS] 才进第 2 天；任一项 [FAIL] 按手册 §9 处理。
"""
from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import baostock as bs

FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
RESULT: dict[str, bool] = {}


def fetch(code: str, fields: str, start: str, end: str, freq: str = "d", adjust: str = "3"):
    rs = bs.query_history_k_data_plus(
        code, fields, start_date=start, end_date=end, frequency=freq, adjustflag=adjust
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields), rs.error_code, rs.error_msg


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULT[name] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def main() -> int:
    lg = bs.login()
    print(f"login: {lg.error_code} {lg.error_msg}")
    if lg.error_code != "0":
        print("登录失败，先查网络/服务端，不要重试超过 45 次")
        return 2

    try:
        # 1 日线字段齐备
        d, ec, msg = fetch("sh.600000", FIELDS, "2024-06-01", "2024-08-01")
        need = {"preclose", "tradestatus", "turn", "amount", "isST", "pctChg"}
        check("1.日线字段齐备", ec == "0" and len(d) > 0 and need <= set(d.columns),
              f"rows={len(d)} 缺={sorted(need - set(d.columns))}")
        if len(d):
            print(d.head(2).to_string(index=False))

        # 2 退市日期
        rs = bs.query_stock_basic(code="sh.600001")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        b = pd.DataFrame(rows, columns=rs.fields)
        ok = len(b) > 0 and str(b.iloc[0]["outDate"]).strip() != "" and b.iloc[0]["status"] == "0"
        check("2.退市日期可得", ok, f"600001 outDate={b.iloc[0]['outDate'] if len(b) else 'n/a'}")

        # 3 停牌标记
        d2, _, _ = fetch("sh.600027", "date,tradestatus", "2024-01-01", "2024-12-31")
        n_susp = int((pd.to_numeric(d2["tradestatus"], errors="coerce") == 0).sum()) if len(d2) else 0
        check("3.停牌标记可用", n_susp >= 1, f"600027 停牌天数={n_susp}")

        # 4 复权序列可得（hfq / qfq）
        h, _, _ = fetch("sh.600000", "date,close", "2024-06-01", "2024-08-01", adjust="1")
        q, _, _ = fetch("sh.600000", "date,close", "2024-06-01", "2024-08-01", adjust="2")
        r, _, _ = fetch("sh.600000", "date,close", "2024-06-01", "2024-08-01", adjust="3")
        ok = len(h) == len(q) == len(r) > 0
        if ok:
            m = (h.rename(columns={"close": "hfq"})
                 .merge(q.rename(columns={"close": "qfq"}), on="date")
                 .merge(r.rename(columns={"close": "raw"}), on="date"))
            for c in ("hfq", "qfq", "raw"):
                m[c] = pd.to_numeric(m[c], errors="coerce")
            m["adj_ratio"] = m["hfq"] / m["raw"]
            m["k"] = m["qfq"] / m["hfq"]
            kstd = float(m["k"].std())
            check("4.复权序列可得", True,
                  f"adj_ratio 首={m['adj_ratio'].iloc[0]:.4f} 末={m['adj_ratio'].iloc[-1]:.4f} "
                  f"qfq/hfq 常数={m['k'].iloc[0]:.6f} std={kstd:.2e}")
        else:
            check("4.复权序列可得", False, f"hfq={len(h)} qfq={len(q)} raw={len(r)}")

        # 5 完整性：行数 vs 交易日历
        rs = bs.query_trade_dates(start_date="2024-01-01", end_date="2024-12-31")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        cal = pd.DataFrame(rows, columns=rs.fields)
        n_td = int((cal["is_trading_day"] == "1").sum()) if len(cal) else 0
        d3, _, _ = fetch("sh.600000", "date,close", "2024-01-01", "2024-12-31")
        check("5.完整性(行数=交易日)", n_td == len(d3) and n_td > 0, f"日历={n_td} 返回={len(d3)}")

        # 6 体积：只记录，不作为通过/失败判据（体积强依赖切片行数）
        try:
            import os, tempfile, pyarrow as pa, pyarrow.parquet as pq
            d4, _, _ = fetch("sh.600079", FIELDS, "2024-01-01", "2024-12-31")
            for c in ("open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"):
                d4[c] = pd.to_numeric(d4[c], errors="coerce")
            tmp = os.path.join(tempfile.gettempdir(), "_ring0_size_probe.parquet")
            pq.write_table(pa.Table.from_pandas(d4, preserve_index=False), tmp,
                           compression="zstd", row_group_size=len(d4))
            sz = os.path.getsize(tmp)
            os.remove(tmp)
            print(f"[INFO] 6.体积 单股切片 {sz} B / {len(d4)} 行 = {sz/max(len(d4),1):.2f} B/行 "
                  f"（单股样本偏大属正常，全市场 40 只 9,680 行实测 43.38 B/行）")
        except Exception as e:  # noqa: BLE001
            print(f"[INFO] 6.体积 测量失败 {type(e).__name__}: {str(e)[:80]}")
    finally:
        bs.logout()

    bad = [k for k, v in RESULT.items() if not v]
    print("\n=== 结论 ===")
    print("全部通过，可进第 2 天" if not bad else f"未通过: {bad} → 按手册 §9 对应分支处理")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
