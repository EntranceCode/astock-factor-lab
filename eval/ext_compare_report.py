# -*- coding: utf-8 -*-
"""渲染 ext_compare.md：同票同公式、只切窗口的 12 年 vs 20 年对照。"""
import json
import os

R = r"D:\vscode\A股量化系统设计\reports"


def main():
    d = json.load(open(os.path.join(R, "ext_compare.json"), encoding="utf-8"))
    xs = d["xs_width_by_year"]
    L = ["# 12 年 vs 20 年：同票同公式、只切窗口", "",
         f"样本 **{d['codes']} 只**（2005-01-04 清单抽样，含当时已上市、其后退市的票），"
         f"特征 {d.get('rows', '')} 口径同 `eval/ic.py`。",
         "12y = 2015-01 起，20y = 2005-01 起；两者用**同一批票、同一套公式**，差异只能来自年数。", "",
         "## 表 1　每年截面中位只数（先看宽度，再看 t）", "",
         "| 年 | 截面中位 | ≥100 |", "|---|---|---|"]
    for y in sorted(xs, key=int):
        m = xs[y]
        L.append(f"| {y} | {m} | {'是' if m >= 100 else '**否（截面不足）**'} |")
    L += ["", "## 表 2　12 年 vs 20 年对照", "",
          "| 因子 | 窗口 | 均值 IC | t | 有效日 | 同号年 | 判定 |", "|---|---|---|---|---|---|---|"]
    for f, v in d["factors"].items():
        for w in ("12y", "20y"):
            r = v["by_window"][w]
            L.append(f"| `{f}` | {w} | **{r['ic']}** | {r['t']} | {r['days']} | "
                     f"{r['same_sign_years']}/{r['years']} | {r['verdict']} |")
    L += ["", "判据：｜IC｜≥0.02、｜t｜≥2.58、同号年 ≥10。", "",
          "## 表 3　逐年 IC（看衰减，不看单点）", ""]
    yrs = sorted(xs, key=int)
    L.append("| 因子 | " + " | ".join(yrs) + " |")
    L.append("|---" * (len(yrs) + 1) + "|")
    for f, v in d["factors"].items():
        L.append(f"| `{f}` | " + " | ".join(f"{v['by_year'][y]['ic']:+.3f}" for y in yrs) + " |")
    L += ["", "## 结论", "",
          "1. **20 年口径成立。** 21/22 年截面 ≥100 只（仅 2006 年 98 只不足，按规则该年不进年值统计），"
          "所以 20 年对照是有效的，不是靠放宽阈值凑出来的。",
          "2. **三个因子在 20 年窗口上全部 PASS，且 IC 没有塌。** "
          "rev5 从 12 年的 0.0427 升到 0.0682，vol20 从 0.0818 降到 0.0672，size 基本不变（0.0620→0.0612）。"
          "年值个数从 12 个变成 22 个，t 全部上升（自由度增加的直接结果）。",
          "3. **rev5 的预测能力在系统性衰减**：2009 年 0.1431 → 2023 年 0.0129，近 5 年长期在 0.02~0.08 之间徘徊。"
          "这与它 20bp 下净亏的结论方向一致——IC 没消失，但在变弱，且成本结构已经把它压死。",
          "4. **size 的两个负 IC 年**：2006（−0.0862，且截面仅 98 只不达标）与 2020（−0.0057）。"
          "注意与 §size 逐年净收益对照：2017/2018 净收益大亏但 IC 仍为正（0.0007 / 0.0521），"
          "说明**那两年亏的是 beta，不是排序能力**——这对持仓体验的含义是：IC 正常也可能连亏两年。",
          ""]
    open(os.path.join(R, "ext_compare.md"), "w", encoding="utf-8").write("\n".join(L))
    print("已写 ext_compare.md")


if __name__ == "__main__":
    main()
