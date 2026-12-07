# -*- coding: utf-8 -*-
r"""adj_ratio 完整性闸门 + 涨跌停越界闸门。必须产出机器可读结果，不能只看日志。

输出：
  reports/adj_ratio_audit.json    逐票跳变数、跳变日期、NaN 计数
  data/quality/bad_returns.parquet 需要把当日收益置 NaN 的 (code, date)
用法：
  & $py "$root\store\check.py"
"""
from __future__ import annotations

import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def load_raw(raw_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, "year=*", "part-*.parquet")))
    if not files:
        return pd.DataFrame()
    frames = [pq.read_table(f).to_pandas() for f in files]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(root, "data", "raw")
    rep_dir = os.path.join(root, "reports")
    q_dir = os.path.join(root, "data", "quality")
    os.makedirs(rep_dir, exist_ok=True)
    os.makedirs(q_dir, exist_ok=True)

    df = load_raw(raw_dir)
    if df.empty:
        print("没有 raw 数据，先跑 collect.py")
        return 2
    print(f"载入 {len(df):,} 行 / {df['code'].nunique()} 只 / {df['date'].min()} ~ {df['date'].max()}")

    # ---- 闸门 1：adj_ratio 负向跳变 ----
    bad_rows = []
    per_code = []
    for code, g in df.groupby("code", sort=False):
        r = g["adj_ratio"]
        d = r.diff()
        neg = d < -1e-6
        n_neg = int(neg.sum())
        nan_ratio = int(r.isna().sum())
        ratio_change_days = int((d.abs() > 1e-9).sum())
        per_code.append({
            "code": code,
            "rows": int(len(g)),
            "neg_jumps": n_neg,
            "nan_ratio": nan_ratio,
            "ratio_change_days": ratio_change_days,
            "first_date": str(g["date"].iloc[0]),
            "last_date": str(g["date"].iloc[-1]),
        })
        if n_neg:
            bad = g.loc[neg, ["code", "date"]].copy()
            bad["reason"] = "adj_ratio_neg_jump"
            bad_rows.append(bad)

    aud = pd.DataFrame(per_code)
    n_bad_stocks = int((aud["neg_jumps"] > 0).sum())
    print(f"\n[闸门1 adj_ratio] 检查 {len(aud)} 只：有负向跳变的 {n_bad_stocks} 只")

    # ---- 闸门 2：涨跌停越界 ----
    viol = ((df["high"] > df["limit_up"] + 0.011) | (df["low"] < df["limit_down"] - 0.011))
    n_viol = int(viol.sum())
    viol_rate = n_viol / max(len(df), 1)
    print(f"[闸门2 涨跌停] 越界 {n_viol:,} 行 / {len(df):,} = {viol_rate:.4%}")
    if n_viol:
        v = df.loc[viol, ["code", "date", "high", "low", "limit_up", "limit_down", "is_st"]].copy()
        v["reason"] = "limit_band_violation"
        bad_rows.append(v[["code", "date", "reason"]])

    # ---- 落盘 ----
    if bad_rows:
        bad = pd.concat(bad_rows, ignore_index=True)
    else:
        bad = pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="object"),
                            "reason": pd.Series(dtype=str)})
    if len(bad):
        bad["date"] = pd.to_datetime(bad["date"]).dt.date
    pq.write_table(pa.Table.from_pandas(bad, preserve_index=False),
                   os.path.join(q_dir, "bad_returns.parquet"), compression="zstd")

    report = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "raw_rows": int(len(df)),
        "codes": int(df["code"].nunique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "gate1_adj_ratio": {
            "codes_checked": int(len(aud)),
            "codes_with_neg_jump": n_bad_stocks,
            "neg_jump_rows": int(aud["neg_jumps"].sum()),
            "nan_ratio_rows": int(aud["nan_ratio"].sum()),
            "pass": bool(n_bad_stocks / max(len(aud), 1) <= 0.05),
            "codes": aud.to_dict("records"),
        },
        "gate2_limit_band": {
            "violation_rows": n_viol,
            "violation_rate": round(viol_rate, 6),
            "pass": bool(viol_rate <= 0.005),
        },
        "bad_returns_rows": int(len(bad)),
    }
    with open(os.path.join(rep_dir, "adj_ratio_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    print(f"\n闸门1 {'PASS' if report['gate1_adj_ratio']['pass'] else 'FAIL'}  "
          f"闸门2 {'PASS' if report['gate2_limit_band']['pass'] else 'FAIL'}  "
          f"→ reports/adj_ratio_audit.json，bad_returns {len(bad)} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
