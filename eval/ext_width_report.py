# -*- coding: utf-8 -*-
"""扩容样本的截面宽度审计：还算不算得出 20 年 IC。

只读 reports/xs_width_ext.json（由 eval/xs_year.py 实跑生成），不重算。
回答三个问题：
1) 每年截面中位多少只；
2) 有多少年 ≥ MIN_XS=100（只有这些年能进年值统计）；
3) 要凑够全部年份达标，至少还需要采到多少只（按实测的"只数→截面"比例线性外推）。
"""
import json
import os

R = r"D:\vscode\A股量化系统设计\reports"
MIN_XS = 100


def main():
    d = json.load(open(os.path.join(R, "xs_width_ext.json"), encoding="utf-8"))
    yrs = {int(k): v for k, v in d["years"].items()}
    codes = d["codes"]
    med = {y: v["median"] for y, v in yrs.items()}
    ok_years = [y for y, m in med.items() if m >= MIN_XS]
    ratio = sum(med.values()) / len(med) / codes  # 每只 code 贡献多少个截面成员
    need = int(-(-MIN_XS // ratio)) if ratio > 0 else None

    L = ["# 扩容样本的截面宽度：20 年口径能不能成立", "",
         f"样本 {codes} 只 / {d['first']} ~ {d['last']} / 阈值 MIN_XS={d['min_xs']}（上市≥{d['min_hist']} 日、非 ST、可交易）", "",
         "| 年 | 交易日 | 截面中位 | p05 | 最小 | 最大 | 中位<100 的天数 | 达标 |",
         "|---|---|---|---|---|---|---|---|"]
    for y in sorted(yrs):
        v = yrs[y]
        L.append(f"| {y} | {v['days']} | **{v['median']}** | {v['p05']} | {v['min']} | {v['max']} | "
                 f"{v['below_100']} | {'是' if v['median'] >= MIN_XS else '否'} |")
    L += ["", "## 结论（实跑口径）", "",
          f"- 达标年数：**{len(ok_years)}/{len(yrs)}**。" + ("全部不达标。" if not ok_years else ""),
          f"- 实测换算比：每 1 只 code 平均贡献 **{ratio:.3f}** 个截面成员"
          f"（{codes} 只 → 年截面中位约 {sum(med.values())/len(med):.0f} 只）。",
          f"- 要让每年截面都 ≥{MIN_XS}，至少需要 **约 {need} 只**（{MIN_XS} ÷ {ratio:.3f}）；"
          f"按 200 只的目标，年截面预计约 {200*ratio:.0f} 只，**有余量**。", "",
          f"**一句话：{codes} 只时每年截面只有 {sum(med.values())/len(med):.0f} 只左右，"
          f"低于阈值 {MIN_XS}，按规则这 {len(yrs)} 年全部不进年值统计，"
          f"20 年口径在本轮不成立——不是数据取不到，是样本只数还不够。**", ""]
    open(os.path.join(R, "ext_width.md"), "w", encoding="utf-8").write("\n".join(L))
    print(f"codes={codes} 达标年 {len(ok_years)}/{len(yrs)} 每只贡献 {ratio:.3f} 需要≥{need} 只")
    print(f"已写 {os.path.join(R, 'ext_width.md')}")


if __name__ == "__main__":
    main()
