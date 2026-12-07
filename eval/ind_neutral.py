# -*- coding: utf-8 -*-
r"""size 的行业中性化：行业内截面排名（不做回归残差）。

方法（预注册见 config/prereg_industry_neutral.json）：
每个交易日、每个行业内对 f_size 做 rank(pct=True)，得到"行业内百分位"；
再用这个百分位跨行业 qcut 五组取 Q5。其余口径与 eval/bt.py 完全一致。

行业内成员 < MIN_IND_N 的行业当日不参与（单只行业 rank 会恒为 1.0，制造假信号）。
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
import size_decomp as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_IND_N = 5
COST_BP = 20.0


def load_ind(root: str) -> pd.DataFrame:
    p = os.path.join(root, "data", "state", "industry.csv")
    d = pd.read_csv(p, dtype={"code": str})
    return d[["code", "ind"]].drop_duplicates("code")


def q5_series(elig: pd.DataFrame, col: str, cost_bp: float = COST_BP) -> tuple[pd.Series, dict]:
    """返回 (逐日净收益, 行业计数累计)。col 为已中性化的排名列。"""
    rows = []
    ind_count = {}
    prev, turn_s = {}, []
    for d, g in elig.groupby("date"):
        x = g[[col, "code", "r_hold", "ind"]].dropna(subset=[col, "r_hold"])
        if len(x) < M.MIN_XS:
            continue
        try:
            lab = pd.qcut(x[col], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        if lab.nunique() < 5:
            continue
        sub = x.loc[lab == 4]
        for k, v in sub["ind"].value_counts().items():
            ind_count[k] = ind_count.get(k, 0) + int(v)
        cur = {c: 1.0 / len(sub) for c in sub["code"]}
        turn_s.append(B.turnover_series(prev, cur))
        prev = cur
        rows.append({"date": d, "gross": float(sub["r_hold"].mean()), "n": len(sub)})
    s = pd.DataFrame(rows).set_index("date")
    s["turn"] = turn_s
    s["net"] = s["gross"] - s["turn"] * cost_bp / 1e4
    tot = sum(ind_count.values()) or 1
    return s, {k: round(v / tot, 4) for k, v in ind_count.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()

    ind = load_ind(a.root)
    panel = S.build(os.path.join(a.root, "data", "raw"))
    panel = panel.merge(ind, on="code", how="left")
    panel["ind"] = panel["ind"].fillna("未知")
    elig = S.eligible(panel)
    cov = float((panel["ind"] != "未知").mean())
    print(f"可成交 {len(elig):,} 行 / {elig['code'].nunique()} 只；行业覆盖 {cov:.1%}", flush=True)

    # 行业中性化：逐日逐行业 rank(pct)
    parts = []
    dropped = 0
    for d, g in elig.groupby("date"):
        n_ind = g["ind"].value_counts()
        ok = n_ind[n_ind >= MIN_IND_N].index
        g = g[g["ind"].isin(ok)]
        dropped += 0
        r = g.groupby("ind")["f_size"].rank(pct=True)
        gg = g.assign(f_size_neu=r)
        parts.append(gg)
    neu = pd.concat(parts, ignore_index=True)
    print(f"中性化后可成交 {len(neu):,} 行（剔除小行业 {len(elig)-len(neu):,} 行）", flush=True)

    base_s, base_dist = q5_series(elig, "f_size")
    neu_s, neu_dist = q5_series(neu, "f_size_neu")

    def pack(s):
        yr = {}
        for y, sub in s["net"].groupby(s.index.year):
            yr[int(y)] = {"ann_net": S.ann(sub), "sharpe": S.sharpe(sub)}
        return {"ann_gross": S.ann(s["gross"]), "ann_net": S.ann(s["net"]),
                "sharpe_net": S.sharpe(s["net"]), "sharpe_gross": S.sharpe(s["gross"]),
                "ann_turnover": round(float(s["turn"].mean()) * 242, 1),
                "med_holdings": int(s["n"].median()), "by_year": yr}

    b, n = pack(base_s), pack(neu_s)
    out = {
        "prereg": "config/prereg_industry_neutral.json",
        "method": "行业内 rank(pct) 后跨行业 qcut 五组",
        "min_ind_n": MIN_IND_N, "cost_bp": COST_BP,
        "industry_source": "baostock query_stock_industry（当前快照，updateDate 见 data/state/industry.csv）",
        "coverage": round(cov, 4),
        "rows_dropped_small_industry": int(len(elig) - len(neu)),
        "baseline": b, "neutral": n,
        "sharpe_drop": round(b["sharpe_net"] - n["sharpe_net"], 3),
        "verdict": ("KILL: 中性化后净夏普 <0.3，大半收益来自行业配置"
                    if n["sharpe_net"] < 0.3 else "PASS: 中性化后净夏普仍 >=0.3"),
        "industry_dist_baseline": dict(sorted(base_dist.items(), key=lambda kv: -kv[1])),
        "industry_dist_neutral": dict(sorted(neu_dist.items(), key=lambda kv: -kv[1])),
        "industry_dist_sum": [round(sum(base_dist.values()), 4), round(sum(neu_dist.values()), 4)],
        "overweight_industries": {k: round(neu_dist.get(k, 0) - base_dist.get(k, 0), 4)
                                  for k in set(list(base_dist) + list(neu_dist))},
    }
    out["overweight_industries"] = dict(sorted(out["overweight_industries"].items(),
                                               key=lambda kv: -abs(kv[1]))[:12])

    print(f"\n基准  : 净年化 {b['ann_net']:+.2%} 夏普 {b['sharpe_net']} 换手 {b['ann_turnover']} 持仓 {b['med_holdings']}")
    print(f"中性化: 净年化 {n['ann_net']:+.2%} 夏普 {n['sharpe_net']} 换手 {n['ann_turnover']} 持仓 {n['med_holdings']}")
    print(f"夏普变化 {out['sharpe_drop']:+.3f} → {out['verdict']}")
    print("\n基准 Q5 行业前 8:", list(out["industry_dist_baseline"].items())[:8])
    print("中性化 Q5 行业前 8:", list(out["industry_dist_neutral"].items())[:8])

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ind_neutral.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n已写 {os.path.join(a.out, 'ind_neutral.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
