# -*- coding: utf-8 -*-
r"""把 backtest.json 渲染成 backtest.md（两张表：五分位毛年化、四档成本净收益）。

不做任何计算以外的加工：所有数字直接取自 backtest.json。
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "reports", "backtest.json")
DST = os.path.join(ROOT, "reports", "backtest.md")
COSTS = ("0", "10", "20", "30")


def pct(v, d=2):
    return "—" if v is None else f"{v:+.{d}%}"


def num(v, d=2):
    return "—" if v is None else f"{v:+.{d}f}"


def share(v):
    return "—" if v is None else f"{v:.1%}"


def main() -> int:
    d = json.load(open(SRC, encoding="utf-8"))
    res = d["results"]
    facs = list(res.keys())
    md = ["# 环1 分层回测（可成交口径 + 四档成本）", "",
          f"样本 {d['codes']} 只 / 可成交 {d['rows_eligible']:,} 行 / {d['days']} 个交易日 / "
          f"日截面中位 {d['xs_median']} 只",
          f"执行口径：{d['execution']}；成本口径：{d['cost_definition']}", "",
          "## 表1 五分位毛年化（未扣成本，多空 = Q5−Q1）", "",
          "| 因子 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5−Q1 毛年化 | 年换手 |",
          "|---|---|---|---|---|---|---|---|"]
    for f in facs:
        q = res[f]["quintiles"]
        ls = res[f]["costs"]["0"]["long_short"]
        md.append(f"| `{f}` | " + " | ".join(pct(q[f'Q{i}']['ann_gross']) for i in range(1, 6))
                  + f" | {pct(ls['ann_gross'])} | {ls['ann_turnover']:.0f} |")

    md += ["", "## 表2 四档双边成本下的净收益（多空 Q5−Q1）", "",
           "| 因子 | 成本 | 毛年化 | 净年化 | 年换手 | 成本占毛收益 | 净夏普 | 净最大回撤 |",
           "|---|---|---|---|---|---|---|---|"]
    for f in facs:
        for bp in COSTS:
            p = res[f]["costs"][bp]["long_short"]
            md.append(f"| `{f}` | {bp}bp | {pct(p['ann_gross'])} | {pct(p['ann_net'])} | "
                      f"{p['ann_turnover']:.0f} | {share(p['cost_share_of_gross'])} | "
                      f"{num(p['net_sharpe'])} | {pct(p['max_drawdown_net'])} |")

    md += ["", "## 表3 纯多头 Q5（A 股不可做空，这是真正可执行的一档）", "",
           "| 因子 | 成本 | 净年化 | 年换手 | 成本占毛收益 | 净夏普 |",
           "|---|---|---|---|---|---|"]
    for f in facs:
        for bp in COSTS:
            p = res[f]["costs"][bp]["long_only_q5"]
            md.append(f"| `{f}` | {bp}bp | {pct(p['ann_net'])} | {p['ann_turnover']:.0f} | "
                      f"{'—' if p['cost_share_of_gross'] is None else format(p['cost_share_of_gross'], '.1%')} | "
                      f"{num(p['net_sharpe'])} |")

    surv = [f for f in facs if res[f]["costs"]["20"]["long_short"]["net_sharpe"] > 0]
    surv_lo = [f for f in facs if res[f]["costs"]["20"]["long_only_q5"]["net_sharpe"] > 0]
    md += ["", f"**20bp 双边成本下净夏普>0：多空 {len(surv)}/{len(facs)}"
           f"（{'、'.join(surv) or '无'}）；纯多头 {len(surv_lo)}/{len(facs)}"
           f"（{'、'.join(surv_lo) or '无'}）。**", ""]
    with open(DST, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print(f"\n已写 {DST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
