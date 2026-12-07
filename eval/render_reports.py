# -*- coding: utf-8 -*-
"""把 size_decomp.json / capital_check.json / rev5_weekly.json 渲染成 md（只读 json，不重算）。"""
import json
import os

R = r"D:\vscode\A股量化系统设计\reports"


def j(name):
    return json.load(open(os.path.join(R, name), encoding="utf-8"))


def pct(v, d=2):
    return "—" if v is None else f"{v:+.{d}%}"


def main():
    sd = j("size_decomp.json")
    L = ["# size 因子拆解：逐年、去两年、口径、容量", "",
         f"样本 {sd['codes']} 只 / 可成交 {sd['rows_eligible']:,} 行 / {sd['window'][0]} ~ {sd['window'][1]}",
         "口径：T 收盘信号 / T+1 开盘买 / T+2 开盘卖 / 可成交过滤同 `eval/bt.py`；成本 20bp 双边；只跑多头 Q5。", ""]

    for k, v in sd["factors"].items():
        L += [f"## {k}（列 `{v['col']}`）", "",
              f"- 全期净年化 **{pct(v['full']['ann_net'])}**，净夏普 **{v['full']['sharpe']}**，"
              f"年换手 **{v['ann_turnover']}** 倍",
              f"- 利润集中度：前 2 年 {v['top2_years']} 合计占总净收益 **{v['top2_share_of_total']:.1%}**", "",
              "| 年 | 净年化 | 净夏普 | 交易日 | 该年净收益合计 |", "|---|---|---|---|---|"]
        for y, s in sorted(v["by_year"].items()):
            L.append(f"| {y} | {pct(s['ann_net'])} | {s['sharpe']} | {s['days']} | {s['sum_net']:+.4f} |")
        L += ["", "| 情景 | 净年化 | 净夏普 |", "|---|---|---|"]
        for kk, vv in v["ex_year"].items():
            lab = "剔除 2015（泡沫年）" if "2015" in kk else "剔除 2021（小微盘年）"
            L.append(f"| {lab} | {pct(vv['ann_net'])} | {vv['sharpe']} |")
        c = v["capacity"]
        L += ["", f"- Q5 持仓板块占比（按只数）：" + "、".join(f"{b} {s:.1%}" for b, s in v["board_share_of_q5"].items()),
              f"- 容量：Q5 单票日成交额中位 **{c['med_amount_of_q5_median_yuan']:,} 元**"
              f"（p10 {c['p10_amount_of_q5_median_yuan']:,} 元），持仓中位 {c['med_holdings']} 只，"
              f"股价中位 {c['med_price_yuan']} 元", ""]

    L += ["## 口径的三处必须说清", "",
          "1. **`size` 不是市值，是成交额。** 配方 `-ln(20日均成交额)`，单位是元；它衡量的是"
          "「流动性最低/关注度最低」，不是「市值最小」。这是与直觉最容易错位的一点。",
          "2. 为了区分「市值效应」与「成交额效应」，另算了一个真·流通市值版本 "
          "`-ln(20日均流通市值)`，其中流通市值 = 成交额 ÷ 换手率。两者都为正，说明**不只是成交额伪影**；"
          "但成交额版本更强（见上对比），所以主结论应理解为「低流动性/低关注度溢价」。",
          "3. **不含科创板，且不含 2016 年后上市的新股**：样本池取自 2016-01-04 的全市场快照，"
          "因此 2016 年后 IPO 与 2019 年后的科创板全部不在池内（板块占比里科创板 0.0% 就是这个原因）。"
          "这是本轮已知的最大覆盖缺口——现实中「小市值/低流动性」收益有相当一部分来自次新股，"
          "而这里完全没有。**所以 +15.55% 不是被高估，反而可能被低估了这部分；但它也意味着"
          "本因子在新股维度上未经检验。**",
          ""]
    open(os.path.join(R, "size_decomp.md"), "w", encoding="utf-8").write("\n".join(L))

    cc = j("capital_check.json")
    sc = j("small_capital_cost.json")
    L2 = [f"# 2 万本金能否复制 size Q5 组合", "",
          f"本金 {cc['capital']:,.0f} 元；Q5 候选 {cc['n_days']} 个交易日；最新一日 {cc['last_day']}。",
          "股价用 T+1 **实际开盘价**（非复权），一手 = 100 股。", "",
          "| N | 每只预算 | 覆盖率中位 | 覆盖率 p10 | 买不起只数 | 实持只数 | 单票最大权重 | 80% 覆盖所需资金 |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in cc["tiers"].items():
        L2.append(f"| {k} | {v['budget_per_name']:,.0f} 元 | **{v['coverage_median']:.0%}** | "
                  f"{v['coverage_p10']:.0%} | {v['unbuyable_median']} | {v['held_median']} | "
                  f"{v['max_weight_median']:.1%} | {v['capital_for_80pct']:,} 元 |")
    L2 += ["", "## 小资金真实成本（最低佣金 5 元会吃掉假设的 20bp）", "",
           "| N | 单只金额 | 实际双边成本 | 净年化 | 净夏普 |", "|---|---|---|---|---|"]
    for k, v in sc.items():
        L2.append(f"| {k} | {v['pos_yuan']:,} 元 | **{v['effective_cost_bp']:.0f} bp** | "
                  f"{pct(v['ann_net'])} | {v['sharpe']} |")
    L2 += ["", "成本算式：`2×5元/单只金额 + 5bp 印花税`。2 万拆 10 只时 2000 元/只，"
           "最低佣金 5 元双边即 50bp，是假设 20bp 的 2.75 倍。", ""]

    try:
        sp = j("sub_portfolio.json")
        L2 += ["## 真的只买 N 只，历史收益还剩多少（年度换仓，100 次随机抽样）", "",
               "“买得起”不等于“跟得住”。这里把 Q5 缩到 N 只、每年换一次仓，用真实成本 bp 回测。", "",
               "| N | 成本 | 随机抽样净年化中位 | p10 ~ p90 | 夏普中位 | 为正概率 | 最低价选股净年化 |",
               "|---|---|---|---|---|---|---|"]
        for k, v in sp["tiers"].items():
            r = v["random"]
            L2.append(f"| {k} | {v['cost_bp']:.0f} bp | **{pct(r['ann_net_median'])}** | "
                      f"{pct(r['ann_net_p10'])} ~ {pct(r['ann_net_p90'])} | {r['sharpe_median']} | "
                      f"{r['pct_positive']:.0%} | {pct(v['cheapest']['ann_net'])} |")
        L2 += ["", f"对照：Q5 全组合（179 只、20bp、换手 7.5）净年化 15.55%、夏普 0.623。", "",
               "**一个必须写下来的陷阱**：如果从 Q5 里挑“信号最强的 10 只”（即成交额最小的 10 只），"
               "毛年化 −9.04%、净 −21.12%、最大回撤 −99.4%——最极端的低流动性是流动性陷阱，不是因子的代表。"
               "**收益在 Q5 的“中段”，不在最尾部。**", ""]
    except FileNotFoundError:
        pass

    open(os.path.join(R, "capital_check.md"), "w", encoding="utf-8").write("\n".join(L2))

    rw = j("rev5_weekly.json")
    L3 = ["# rev5 周频假设（预注册检验）", "",
          f"预注册：`config/prereg_rev5_weekly.json`（跑之前写的）。{rw['first']} ~ {rw['last']}，"
          f"{rw['weeks']} 个有效周，截面中位 {rw['xs_median']} 只。", "",
          "| 指标 | 预注册预期 | 实测 | 是否命中 |", "|---|---|---|---|",
          f"| 年换手 | 33（区间 25~45） | **{rw['ann_turnover']}** | 命中 |",
          f"| 成本占毛利 | 30%（区间 20~45%） | **{rw['cost_share_of_gross']:.1%}** | 未命中 |",
          f"| 净夏普@20bp | >0，点估计 0.4 | **{rw['sharpe_net']}** | 未命中 |",
          f"| 净年化 | 未预设具体值 | {pct(rw['ann_net'])} | — |",
          f"| 毛利年化 | — | {pct(rw['ann_gross'])} | — |", "",
          "## 判据（m=5 → 双侧临界 2.576）", "",
          f"- IC 均值 {rw['ic_mean']}，t = **{rw['ic_t']}** ≥ 2.576：通过",
          f"- 同号年 **{rw['ic_same_sign_years']}/{rw['ic_years']}** ≥ 10：通过",
          f"- 扣 20bp 后净夏普 **{rw['sharpe_net']}** > 0：**未通过**", "",
          f"**结论：三条缺一即判死 → rev5 周频判死。** 换手从 166.8 降到 38.6（降频有效），"
          f"但毛利同步塌到 {pct(rw['ann_gross'])}，成本占比仍高达 {rw['cost_share_of_gross']:.0%}。"
          "按预注册规则，不再降到月频继续试。", ""]
    open(os.path.join(R, "rev5_weekly.md"), "w", encoding="utf-8").write("\n".join(L3))
    print("已写 size_decomp.md / capital_check.md / rev5_weekly.md")


if __name__ == "__main__":
    main()
