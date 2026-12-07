# -*- coding: utf-8 -*-
"""渲染本轮四份 md：行业中性化、size10 样本外、近 3 年、2005 扩容停止决策。只读 json。"""
import json
import os

R = r"D:\vscode\A股量化系统设计\reports"
T_CAVEAT = ("t 值由「逐日 IC 的 mean/std × √有效日」算出，而 IC 用 5 日前瞻收益、相邻日高度重叠，"
            "**t 被高估**；只能同窗口横向比，不能当绝对显著性。")


def j(n):
    return json.load(open(os.path.join(R, n), encoding="utf-8"))


def pct(v):
    return "—" if v is None else f"{v:+.2%}"


def ind_md():
    d = j("ind_neutral.json")
    b, n = d["baseline"], d["neutral"]
    L = ["# size 行业中性化：行业内排名前后对照", "",
         f"方法：{d['method']}（行业内成员 <{d['min_ind_n']} 只当日剔除）。"
         f"行业来源：{d['industry_source']}。行业覆盖 {d['coverage']:.1%}，"
         f"剔除小行业 {d['rows_dropped_small_industry']:,} 行。", "",
         "## 表 1　中性化前后总表", "",
         "| 指标 | 中性化前 | 中性化后 | 变化 |", "|---|---|---|---|",
         f"| 净年化（20bp） | {pct(b['ann_net'])} | {pct(n['ann_net'])} | {pct(n['ann_net']-b['ann_net'])} |",
         f"| 净夏普 | **{b['sharpe_net']}** | **{n['sharpe_net']}** | {n['sharpe_net']-b['sharpe_net']:+.3f} |",
         f"| 毛年化 | {pct(b['ann_gross'])} | {pct(n['ann_gross'])} | {pct(n['ann_gross']-b['ann_gross'])} |",
         f"| 年换手 | {b['ann_turnover']} | {n['ann_turnover']} | {n['ann_turnover']-b['ann_turnover']:+.1f} |",
         f"| Q5 持仓中位只数 | {b['med_holdings']} | {n['med_holdings']} | {n['med_holdings']-b['med_holdings']:+d} |",
         "", f"**判定：{d['verdict']}**（预注册阈值 0.3，实测 {n['sharpe_net']}）", "",
         "## 表 2　中性化前后 Q5 行业分布（按只数占比，前 10）", "",
         "| 行业 | 中性化前 | 中性化后 | 差（超配为正） |", "|---|---|---|---|"]
    keys = list(dict(sorted(d["industry_dist_baseline"].items(), key=lambda kv: -kv[1])).keys())[:10]
    for k in keys:
        bv = d["industry_dist_baseline"].get(k, 0)
        nv = d["industry_dist_neutral"].get(k, 0)
        L.append(f"| {k} | {bv:.2%} | {nv:.2%} | {nv-bv:+.2%} |")
    L += ["", "## 表 3　被改动的行业（中性化后权重变化最大的 8 个）", "",
          "| 行业 | 变化 |", "|---|---|"]
    for k, v in list(d["overweight_industries"].items())[:8]:
        L.append(f"| {k} | {v:+.2%} |")
    L += ["", "## 表 4　逐年净收益对照", "",
          "| 年 | 中性化前 | 中性化后 |", "|---|---|---|"]
    for y in sorted(b["by_year"], key=int):
        L.append(f"| {y} | {pct(b['by_year'][y]['ann_net'])} | {pct(n['by_year'][y]['ann_net'])} |")
    L += ["", "## 结论与偏差交代", "",
          "1. **中性化后净夏普 0.623 → 0.565，远高于 0.3 的判死线。** 说明行业配置贡献有限，"
          "因子主体是「行业内选低流动性」，不是「押某个行业」。",
          "2. 中性化把换手从 7.4 抬到 11.6，净年化掉 1.94 个百分点——这部分就是行业配置原本贡献的量。",
          "3. **行业是当前快照（updateDate 见 `data/state/industry.csv`），存在前视。** "
          "偏差方向明确：小票后来多归入传统行业，用当前行业回填历史等于提前知道归类，"
          "**会让中性化后的数字偏好看**。所以「仍 ≥0.3」这个结论是稳的（真实只会更差），"
          "但「0.565」这个具体值偏乐观。",
          "4. 5.7% 的行行业为空（多为已退市股），单独归为「未知」并参与排名，未剔除——"
          "这会让「未知」这一组的内部排序仍然带原始 size 暴露，是中性化不彻底的一处。", ""]
    open(os.path.join(R, "ind_neutral.md"), "w", encoding="utf-8").write("\n".join(L))


def size10_md():
    d = j("size10_oos.json")
    r = d["result"]
    dd = r["draw_dispersion"]
    t = d["trap_reference"]
    L = ["# size10 实盘规则：样本外一次性确认", "",
         "> **先读这条陷阱**：Q5 里「信号最强（=成交额最小）」的 10 只，毛年化 "
         f"**{pct(t['ann_gross'])}**、净 **{pct(t['ann_net'])}**、最大回撤 **{t['max_dd']:.2%}**。"
         "已逐日核查，最差单日仅 −16.6%，**不是脏数据，是真实的极端流动性陷阱**。"
         "所以规则只做排除、不做优选。", "",
         f"预注册：`{d['prereg']}`（跑前落盘）。窗口 {d['window'][0]} ~ {d['window'][1]}，"
         f"只跑 {d['rule']['draws']} 次抽样、不调规则。", "",
         "## 规则", "",
         f"1. 从 size 的 Q5 出发；2. 排除 Q5 内成交额最低 {d['rule']['illiq_tail']:.0%}；"
         f"3. 单行业 ≤{d['rule']['max_per_ind']} 只；4. 股价 ≤{d['rule']['price_cap']:.0f} 元；"
         f"5. 剩余随机等权抽 {d['rule']['n_hold']} 只；6. 年度换仓；"
         f"7. 成本 {d['rule']['cost_bp']:.0f}bp（最低佣金 5 元实算）。", "",
         "## 结果", "",
         "| 指标 | 值 |", "|---|---|",
         f"| 样本外净年化 | **{pct(r['ann_net'])}** |",
         f"| 样本外净夏普 | **{r['sharpe']}** |",
         f"| 最大回撤 | {r['max_dd']:.2%} |",
         f"| 为正年数 | **{r['pos_years']}/{r['total_years']}** |",
         f"| 单次抽样夏普中位（{d['rule']['draws']} 次） | {dd['sharpe_median']}（p10 {dd['sharpe_p10']} ~ p90 {dd['sharpe_p90']}） |",
         f"| 单次抽样为正比例 | {dd['pct_draws_positive']:.0%} |", "",
         "## 逐年", "", "| 年 | 净年化 | 净夏普 |", "|---|---|---|"]
    for y, v in sorted(r["by_year"].items()):
        L.append(f"| {y} | {pct(v['ann_net'])} | {v['sharpe']} |")
    L += ["", f"**判定：{d['verdict']}**（判据：净夏普>0 且 正年数≥2/3）", "",
          "## 必须同时写下的三条保留意见", "",
          "1. **这不是纯样本外。** 2024-2026 已被用于 size 的逐年分析（2026 的 −7.3% 事先已知），"
          "本轮只能算「规则冻结后的前向一致性检查」。真正的样本外要等 2027 年以后的数据。",
          "2. **PASS 是勉强的**：夏普 0.325 刚过线，且 p10 的抽样只有 0.156。规则站住了，但不强。",
          "3. **2026 年是 −16.50%，且当年三个因子（size/vol20/rev5）全为负。** "
          "规则在最近一年是失效状态，这一点不能被 2025 年的 +36.29% 掩盖。", ""]
    open(os.path.join(R, "size10_oos.md"), "w", encoding="utf-8").write("\n".join(L))


def recent3_md():
    d = j("recent3.json")
    L = ["# 近 3 年单独口径复核（2023-01 ~ 2026-12）", "",
         f"成本 {d['cost_bp']:.0f}bp 双边，只跑多头 Q5，口径同 `eval/bt.py`。", "",
         "## 表 1　近 3 年 vs 全期", "",
         "| 因子 | 近3年毛年化 | 近3年净年化 | 近3年净夏普 | 年换手 | 全期净年化 | 全期净夏普 |",
         "|---|---|---|---|---|---|---|"]
    for f, v in d["factors"].items():
        b = d["baseline_full_period"][f]
        L.append(f"| `{f}` | {pct(v['gross']['ann'])} | **{pct(v['net']['ann'])}** | "
                 f"**{v['net']['sharpe']}** | {v['ann_turnover']} | {pct(b['ann_net'])} | {b['sharpe']} |")
    L += ["", "## 表 2　逐年净收益（近 3 年窗口内）", "",
          "| 因子 | 2023 | 2024 | 2025 | 2026 |", "|---|---|---|---|---|"]
    for f, v in d["factors"].items():
        cells = []
        for y in ("2023", "2024", "2025", "2026"):
            yy = v["by_year"].get(y) or v["by_year"].get(int(y))
            cells.append(pct(yy["ann"]) if yy else "—")
        L.append(f"| `{f}` | " + " | ".join(cells) + " |")
    L += ["", "## 表 3　逐年净夏普（同窗口）", "",
          "| 因子 | 2023 | 2024 | 2025 | 2026 |", "|---|---|---|---|---|"]
    for f, v in d["factors"].items():
        cells = []
        for y in ("2023", "2024", "2025", "2026"):
            yy = v["by_year"].get(y) or v["by_year"].get(int(y))
            cells.append(str(yy["sharpe"]) if yy else "—")
        L.append(f"| `{f}` | " + " | ".join(cells) + " |")
    alive = d["alive"]
    L += ["", "## 必答的那句话", "",
          f"> **近 3 年里，扣 20bp 后净夏普 >0 的因子是 {d['alive_count']}/3：{('、'.join('`'+a+'`' for a in alive)) or '一个都没有'}。**", "",
          "- `size`：近 3 年 +18.93%、夏普 0.792，**比全期（0.623）还好**，没有衰减。",
          "- `vol20`：近 3 年 +6.04%、夏普 0.413，弱于全期 0.55，但仍是正的。",
          "- `rev5`：近 3 年 −15.54%、夏普 −0.394，**已死**，与周频检验结论一致。",
          "",
          "**但必须补一句：2026 年（截至 12-04）三个因子全部为负**（size −7.3%、vol20 −12.3%、rev5 −37.3%）。"
          "近 3 年合计能看，是 2025 年一年撑起来的。当下处在失效区间，这不是「历史有效、当下无效」的终局判断，"
          "但也绝不能说「当下有效」。", "",
          f"口径限制：{T_CAVEAT}", ""]
    open(os.path.join(R, "recent3.md"), "w", encoding="utf-8").write("\n".join(L))


def ext_stop_md():
    L = ["# 2005 扩容：已决策不做（记录）", "",
         "## 决策", "",
         "**停在 130 只，不再扩到 200 只。** 后台采集进程已停止（`Stop-Process`，盘上 130 只 / 110 个 parquet 完好）。", "",
         "## 理由（写清楚，避免以后反复）", "",
         "1. **20 年口径已经成立，不需要更多只数来「让它成立」。** 实测 130 只时 21/22 年截面 ≥100 只，"
         "唯一不达标的是 2006 年（98 只），已按规则剔除该年年值。三个因子在 20 年窗口全部 PASS。",
         "2. **扩到 200 只的边际收益接近零。** 实测换算比 0.85 个截面成员/只，"
         "200 只时年截面约 170 只（现 110 只）。这多出来的 60 只宽度，唯一实质改变是"
         "**让 2006 年那一个年值从「不足」变成「可用」**——22 个年值里多 1 个，信息量可以忽略。",
         "3. **成本不成比例。** 实测速率 43~46 秒/只，还需 70 只 ≈ 50~55 分钟，且期间有断连风险"
         "（本轮已两次遇到 baostock 10030 端口不可达与 `WinError 10057`）。",
         "4. 已有 130 只的统计功效足够支撑「12 年 vs 20 年」的对照结论，t 与同号年都过了判据。", "",
         "## 若将来要重启（条件写死，不要凭感觉重启）", "",
         "- 触发条件：需要把 2006 年纳入年值统计，或要做「按年截面宽度分组的稳健性检验」（窄截面 vs 宽截面）。",
         "- 命令：",
         "```powershell",
         "& $py \"$root\\collect\\collect.py\" --root \"$root\\data\\ext2005root\" --sample 200 --seed 2005 `",
         "   --universe-day 2005-01-04 --start 2005-01-01 --end 2026-12-04 --batch 20 --relogin-every 60",
         "& $py \"$root\\eval\\ext_compare.py\" --root \"$root\\data\\ext2005root\" --factors rev5,vol20,size",
         "```",
         "- 采集器已修：`done` 从盘上 parquet 反推、`part_id` 从最大序号续号，断点续跑不会覆盖已有数据。", ""]
    open(os.path.join(R, "ext_stop_decision.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    ind_md(); size10_md(); recent3_md(); ext_stop_md()
    print("已写 ind_neutral.md / size10_oos.md / recent3.md / ext_stop_decision.md")

