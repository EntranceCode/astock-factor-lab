# -*- coding: utf-8 -*-
r"""2026 是否失效：第一步判定（不含归因）。

预注册：config/prereg_attrib2026.json（先落盘，再跑）。
口径：所有年份一律截到 [当年 01-01, 当年 12-04]，逐日净收益累乘 -1，成本 20bp。
参考分布 = 2005..2025，2026 不进入参考集（否则循环论证）。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import size_decomp as S  # noqa: E402
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext2005root")
CUT_MD = (12, 4)      # 12-04
MIN_DAYS = 100
COST_BP = 20.0
PREREG = os.path.join(ROOT, "config", "prereg_attrib2026.json")


def in_window(dates: pd.Series) -> pd.Series:
    """[当年 01-01, 当年 12-04]，按 月日 判断（跨年自动成立）。"""
    md = dates.dt.month * 100 + dates.dt.day
    return md <= CUT_MD[0] * 100 + CUT_MD[1]


def yearly(d: pd.DataFrame) -> dict:
    out = {}
    for y, sub in d.groupby(d.index.year):
        if len(sub) < MIN_DAYS:
            continue
        out[int(y)] = {
            "days": int(len(sub)),
            "ret": round(float(np.prod(1 + sub["net"].to_numpy()) - 1), 6),
            "gross_ret": round(float(np.prod(1 + sub["gross"].to_numpy()) - 1), 6),
            "sharpe": S.sharpe(sub["net"]),
        }
    return out


def neg_streak(years: list[int], vals: dict) -> int:
    best = cur = 0
    for y in years:
        if vals[y]["ret"] < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def integrity(panel: pd.DataFrame, elig: pd.DataFrame) -> dict:
    """数据完整性：逐年覆盖，防止把数据缺口当失效。"""
    p = panel.copy()
    p["year"] = p["date"].dt.year
    p["inw"] = in_window(p["date"])
    e = elig.copy()
    e["year"] = e["date"].dt.year
    rows = []
    for y in sorted(p["year"].unique()):
        pw = p[(p["year"] == y) & p["inw"]]
        ew = e[e["year"] == y]
        if len(pw) == 0:
            continue
        days = pw["date"].nunique()
        rows.append({
            "year": int(y),
            "window_days": int(days),
            "codes_in_window": int(pw["code"].nunique()),
            "rows": int(len(pw)),
            "suspend_rate": round(float((pw["tradestatus"] != 1).mean()), 4),
            "eligible_rows": int(len(ew)),
            "eligible_per_day": round(float(len(ew) / days), 1),
            "eligible_codes": int(ew["code"].nunique()),
        })
    return {r["year"]: r for r in rows}


def main() -> int:
    prereg = json.load(open(PREREG, encoding="utf-8"))
    print(f"预注册已读：{os.path.basename(PREREG)}（{prereg['frozen_at']}）", flush=True)

    panel = S.build(os.path.join(EXT, "data", "raw"))
    elig = S.eligible(panel)
    print(f"面板 {len(panel):,} 行 / {panel['code'].nunique()} 只；可成交 {len(elig):,} 行 "
          f"/ {elig['code'].nunique()} 只；日期 {elig['date'].min().date()} ~ {elig['date'].max().date()}",
          flush=True)

    integ = integrity(panel, elig)

    res = {"prereg": "config/prereg_attrib2026.json", "root": "data/ext2005root",
           "cut_month_day": "12-04", "cost_bp": COST_BP, "factors": {}}

    for name, col in (("size", "f_size"), ("vol20", "f_vol20")):
        e = elig[in_window(elig["date"])]
        d = S.q5_daily(e, col, cost_bp=COST_BP)
        yr = yearly(d)
        yrs = sorted(yr)
        ref = [y for y in yrs if y != 2026]
        vals_ref = {y: yr[y]["ret"] for y in ref}
        r26 = yr[2026]["ret"]
        worst_ref = min(vals_ref.values())
        best_ref = max(vals_ref.values())
        neg_share = float(np.mean([v < 0 for v in vals_ref.values()]))
        ratio = abs(r26) / abs(worst_ref) if worst_ref < 0 else None
        lt = sum(1 for v in vals_ref.values() if v < r26)
        gt = sum(1 for v in vals_ref.values() if v > r26)
        f = {
            "window_full": [str(d.index.min().date()), str(d.index.max().date())],
            "by_year": yr,
            "year_count": len(yrs),
            "ref_years": [ref[0], ref[-1]],
            "ref_count": len(ref),
            "neg_share": round(neg_share, 4),
            "neg_years": sorted([y for y, v in vals_ref.items() if v < 0]),
            "worst_ref": {"year": min(vals_ref, key=vals_ref.get), "ret": round(worst_ref, 6)},
            "best_ref": {"year": max(vals_ref, key=vals_ref.get), "ret": round(best_ref, 6)},
            "max_neg_streak_ref": neg_streak(ref, yr),
            "r2026": r26,
            "ratio_vs_worst": round(ratio, 4) if ratio is not None else None,
            "rank_from_worst": int(1 + lt),
            # 定义统一：pct_years_worse = 历史上比 2026 更差的年份占比；这个值 <=0.20 才是"落在最差 20% 分位"
            "pct_years_worse": round(lt / len(ref), 4),
            "pct_years_better": round(gt / len(ref), 4),
            "in_worst_quintile": bool((lt / len(ref)) <= 0.20),
        }
        res["factors"][name] = f
        print(f"\n{name}: 年值 {len(yrs)} 个 ({yrs[0]}~{yrs[-1]})，2026 净 {r26:+.2%} "
              f"({yr[2026]['days']} 日)", flush=True)
        print(f"  参考集负年 {int(neg_share*len(ref))}/{len(ref)} = {neg_share:.1%}，"
              f"最差 {f['worst_ref']['year']} {worst_ref:+.2%}，最好 {f['best_ref']['year']} {best_ref:+.2%}，"
              f"最长连负 {f['max_neg_streak_ref']} 年", flush=True)
        print(f"  2026 跌幅/最差 = {f['ratio_vs_worst']}；从最差数排第 {f['rank_from_worst']}；"
              f"历史比它更差的占 {f['pct_years_worse']:.1%}，比它好的占 {f['pct_years_better']:.1%}", flush=True)

    # ---- 分支判定（严格照预注册）----
    s = res["factors"]["size"]
    v = res["factors"]["vol20"]
    sync_neg = (s["r2026"] < 0) and (v["r2026"] < 0)
    sync_quint = sync_neg and s["in_worst_quintile"] and v["in_worst_quintile"]

    c1 = s["neg_share"] >= 0.25
    c2 = s["ratio_vs_worst"] is not None and s["ratio_vs_worst"] <= 0.25
    c3 = s["rank_from_worst"] > 3
    branch_a = c1 and c2 and c3
    boundary = s["ratio_vs_worst"] is not None and 0.24 <= s["ratio_vs_worst"] <= 0.26

    # 数据完整性门禁：2026 vs 2025 持仓/覆盖偏离 >20%
    def dev(field):
        a, b = integ[2026][field], integ[2025][field]
        return round(float(abs(a - b) / b), 4) if b else None
    gate = {"eligible_per_day": dev("eligible_per_day"), "eligible_rows": dev("eligible_rows"),
            "suspend_rate": round(float(integ[2026]["suspend_rate"] - integ[2025]["suspend_rate"]), 4)}
    data_ok = all(x is None or abs(x) <= 0.20 for x in gate.values())

    res["integrity"] = {str(k): vv for k, vv in integ.items()}
    res["data_integrity_gate"] = {"deltas_2026_vs_2025": gate, "pass": bool(data_ok)}
    res["sync"] = {"both_negative_2026": bool(sync_neg),
                   "size_2026": s["r2026"], "vol20_2026": v["r2026"],
                   "both_bottom_quintile": bool(sync_quint)}
    res["decision"] = {
        "criteria": {"neg_share>=0.25": bool(c1), "ratio<=0.25": bool(c2), "rank_from_worst>3": bool(c3)},
        "branch": "A_normal" if branch_a else "B_deviation",
        "label": "未失效，属常态波动" if branch_a else "偏离历史常态，需归因",
        "boundary_flag": bool(boundary),
        "data_gate_passed": bool(data_ok),
    }
    print(f"\n分支：{res['decision']['branch']} → {res['decision']['label']}")
    print(f"  判据 {res['decision']['criteria']}  边界={boundary}  数据门禁通过={data_ok}")
    print(f"  2026 vs 2025 覆盖偏离 {gate}")

    out = os.path.join(ROOT, "reports")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "attrib_2026.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
