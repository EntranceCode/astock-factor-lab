# -*- coding: utf-8 -*-
r"""2 万本金能不能复制 Q5 组合：一手（100 股）整手约束下的可建仓比例。

这是用户真实约束（几千到几万本金），必须回答"能不能执行"，而不是"回测好不好看"。

口径：
- 目标组合：某日 Q5 里信号最强的 N 只（N=10/20/30），等权，每只预算 20000/N。
- 可建仓：100 × 实际股价 ≤ 预算。股价用 T+1 开盘价（真实可成交价，非复权价）。
- 覆盖率 = 能买进一手的只数 / N。
- 实际可持有只数 = min(N, 可买只数)。
- 单票最大权重 = 能买进的票里最贵那只的一手金额 / 20000。
- 80% 覆盖率所需资金 = 100 × N × Q5 价格的 80 分位（直接算，不估）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt as B  # noqa: E402
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPITAL = 20000
LOTS = (10, 20, 30)


def q5_candidates(elig: pd.DataFrame, col: str) -> dict:
    """逐日：Q5 成员的 (code, 股价, 因子值)。股价用 T+1 开盘（真实价，非复权）。"""
    out = {}
    for d, g in elig.groupby("date"):
        x = g[[col, "code", "next_open"]].dropna()
        if len(x) < M.MIN_XS:
            continue
        try:
            lab = pd.qcut(x[col], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < 5:
            continue
        sub = x.loc[lab == 4].sort_values(col, ascending=False)  # 信号最强在前
        out[d] = sub[["code", "next_open"]].to_numpy()
    return out


def assess(cands: dict, n_lot: int, capital: float = CAPITAL) -> dict:
    budget = capital / n_lot
    cov, maxw, held, unbuy, prices = [], [], [], [], []
    for d, arr in cands.items():
        take = arr[:n_lot]
        px = take[:, 1].astype(float)
        prices.append(px)
        one_lot = 100.0 * px
        ok = one_lot <= budget + 1e-9
        cov.append(float(ok.mean()))
        held.append(int(ok.sum()))
        unbuy.append(int((~ok).sum()))
        if ok.any():
            maxw.append(float(one_lot[ok].max() / capital))
        else:
            maxw.append(np.nan)
    allpx = np.concatenate(prices) if prices else np.array([])
    p80 = float(np.percentile(allpx, 80)) if len(allpx) else np.nan
    return {
        "N": n_lot,
        "budget_per_name": round(budget, 0),
        "days": len(cov),
        "coverage_median": round(float(np.nanmedian(cov)), 4),
        "coverage_p10": round(float(np.nanpercentile(cov, 10)), 4),
        "held_median": int(np.nanmedian(held)),
        "unbuyable_median": int(np.nanmedian(unbuy)),
        "concentrated_to_median": int(np.nanmedian(held)),
        "max_weight_median": round(float(np.nanmedian(maxw)), 4),
        "max_weight_p90": round(float(np.nanpercentile(maxw, 90)), 4),
        "price_median": round(float(np.median(allpx)), 2),
        "price_p80": round(p80, 2),
        "capital_for_80pct": int(round(100 * n_lot * p80)),
    }


def selfcheck() -> int:
    ok = True

    def chk(n, c, e=""):
        nonlocal ok
        ok = ok and bool(c)
        print(f"  [{'PASS' if c else 'FAIL'}] {n}{('  ' + e) if e else ''}")

    # 造一个假 Q5：10 只，价格 1 元 / 100 元 各半
    arr = np.array([[f"c{i}", 1.0 if i % 2 == 0 else 100.0] for i in range(10)])
    r = assess({"d1": arr}, 10, 20000)
    chk("a. 预算 2000 时 1 元的买得起", r["coverage_median"] == 0.5, f"覆盖 {r['coverage_median']:.2f}")
    chk("b. 100 元一手=1 万 > 2000，买不起", r["unbuyable_median"] == 5, f"买不起 {r['unbuyable_median']}")
    r2 = assess({"d1": arr}, 10, 200000)
    chk("c. 预算放大到 2 万后 10 只全买得起", r2["coverage_median"] == 1.0, f"覆盖 {r2['coverage_median']:.2f}")
    chk("d. 单票最大权重 = 一手金额/本金", abs(r2["max_weight_median"] - 10000 / 200000) < 1e-6,
        f"{r2['max_weight_median']:.4f}")
    chk("e. 80% 覆盖资金 = 100×N×价格P80", r2["capital_for_80pct"] == int(round(100 * 10 * np.percentile(arr[:, 1].astype(float), 80))),
        f"{r2['capital_for_80pct']:,}")
    print("自检全部通过" if ok else "自检未通过")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--capital", type=float, default=CAPITAL)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()

    panel = B.build_panel(os.path.join(a.root, "data", "raw"), None)
    elig = B.eligible(panel)
    cands = q5_candidates(elig, "f_size")
    last_d = max(cands)
    print(f"Q5 候选 {len(cands)} 个交易日，最新 {last_d.date()}", flush=True)

    res = {"capital": a.capital, "factor": "f_size",
           "n_days": len(cands), "last_day": str(last_d.date()), "tiers": {}}
    for n in LOTS:
        r = assess(cands, n, a.capital)
        res["tiers"][str(n)] = r
        print(f"\nN={n:2d} 每只预算 {r['budget_per_name']:,.0f} 元")
        print(f"  覆盖率中位 {r['coverage_median']:.1%}（p10 {r['coverage_p10']:.1%}）")
        print(f"  买不起 {r['unbuyable_median']} 只 → 实际持有 {r['held_median']} 只")
        print(f"  单票最大权重中位 {r['max_weight_median']:.1%}（p90 {r['max_weight_p90']:.1%}）")
        print(f"  Q5 股价中位 {r['price_median']:.2f} 元，P80 {r['price_p80']:.2f} 元")
        print(f"  80% 覆盖所需资金 {r['capital_for_80pct']:,} 元")

    # 最新一日的一个具体例子，便于人工核对
    arr = cands[last_d]
    ex = []
    for n in LOTS:
        budget = a.capital / n
        ok = 100 * arr[:n, 1].astype(float) <= budget
        ex.append({"N": n, "budget": round(budget), "affordable": int(ok.sum()),
                   "unaffordable_codes": [arr[i, 0] for i in range(min(n, len(arr))) if not ok[i]][:5]})
    res["example_last_day"] = ex

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "capital_check.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {os.path.join(a.out, 'capital_check.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
