# -*- coding: utf-8 -*-
r"""因子相关性与簇划分：5 个因子到底等于几个独立下注。

两套口径同时给，因为问的不是同一件事：
  (A) 因子值相关：每天横截面上把因子值转成排名（秩），算两两 Spearman，
      再对天数取均值。度量"选出来的股票重叠多少"。
  (B) 多空组合收益相关：每个因子每天做 top20% - bottom20% 的等权多空，
      用次日收益算，得到日频收益序列，再算两两相关。度量"赌的是不是同一件事"。
判定用 (B)，因为下注数是由收益共动决定的，不是由排名重叠决定的；(A) 用来交叉验证。

聚类：average linkage，距离 d = 1 - |ρ|，切在 |ρ| >= 0.7。
0.7 的理由不是"习惯"：两个等权因子 vol 相同、相关 ρ 时，合成波动降幅 =
1 - sqrt((1+ρ)/2)。ρ=0.7 只降 7.8%，ρ=0.5 降 13.4%，ρ=0.3 降 19.4%。
即 ρ>=0.7 时第二个因子几乎不提供分散化，合并掉的信息代价 < 8%，所以并簇。
另给 0.6 / 0.8 两档敏感性，避免结论挂在单一阈值上。

独立下注数另用特征值参与率 N_eff = (Σλ)² / Σλ² 交叉度量（不依赖聚类阈值）。

用法：
  & $py "$root\eval\corr.py"          # 出报告
  & $py "$root\eval\corr.py" --selfcheck
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402  复用同一套 load / build_features，避免两份口径

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT = 0.7
CUT_GRID = (0.6, 0.7, 0.8)
MIN_XS = M.MIN_XS


# ---------------- 两套相关矩阵 ----------------
def value_corr(feat: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """日频横截面秩相关的天数均值。"""
    keys = [f"f_{f}" for f in factors]
    out = pd.DataFrame(np.eye(len(factors)), index=factors, columns=factors)
    per_day = {f: [] for f in factors}
    for _, g in feat.groupby("date"):
        if len(g) < MIN_XS:
            continue
        r = g[keys].rank()
        for i, a in enumerate(factors):
            for b in factors[i + 1:]:
                pair = r[[f"f_{a}", f"f_{b}"]].dropna()
                if len(pair) < MIN_XS:
                    continue
                per_day[a].append((b, pair.iloc[:, 0].corr(pair.iloc[:, 1])))
    acc = {f: {} for f in factors}
    for a in factors:
        for b, v in per_day[a]:
            acc[a].setdefault(b, []).append(v)
    for a in factors:
        for b, vs in acc[a].items():
            m = float(np.nanmean(vs))
            out.loc[a, b] = out.loc[b, a] = m
    return out


def ls_returns(feat: pd.DataFrame, factors: list[str], n_q: int = 5) -> pd.DataFrame:
    """每个因子每日 top/bottom 分位的等权多空收益（用次日收益），返回日频序列。"""
    cols = {}
    for i, f in enumerate(factors):
        col = f"f_{f}"
        recs = []
        for d, g in feat.groupby("date"):
            x = g[[col, "fwd1"]].dropna()
            if len(x) < MIN_XS:
                continue
            try:
                q = pd.qcut(x[col], n_q, labels=False, duplicates="drop")
            except ValueError:
                continue
            top = x.loc[q == q.max(), "fwd1"].mean()
            bot = x.loc[q == q.min(), "fwd1"].mean()
            if np.isfinite(top) and np.isfinite(bot):
                recs.append((d, top - bot))
        cols[f] = pd.Series(dict(recs), dtype=float)
    return pd.DataFrame(cols).sort_index()


def neff(corr: pd.DataFrame) -> float:
    """特征值参与率：相关矩阵有几个"有效独立方向"。"""
    lam = np.linalg.eigvalsh(corr.to_numpy(dtype=float))
    lam = np.clip(lam, 1e-12, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


# ---------------- 聚类 ----------------
def cluster(corr: pd.DataFrame, cut: float = CUT) -> dict[str, int]:
    d = 1.0 - corr.abs().to_numpy(dtype=float)
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2.0
    z = linkage(squareform(d, checks=False), method="average")
    lab = fcluster(z, t=1.0 - cut, criterion="distance")
    return dict(zip(corr.index, lab.tolist()))


# ---------------- 自检 ----------------
def test_corr_selfcheck(verbose: bool = True) -> bool:
    """证明相关度量能区分"同一件事"和"两件事"，而不是恒返回 0 或恒 1。"""
    rng = np.random.default_rng(11)
    n_day, n_code = 60, 150
    dates = pd.bdate_range("2020-01-01", periods=n_day)
    base = rng.normal(size=(n_day, n_code))
    f = pd.DataFrame({
        "date": np.repeat(dates, n_code),
        "code": np.tile([f"s{i:03d}" for i in range(n_code)], n_day),
        "f_a": base.reshape(-1),
        "f_b": base.reshape(-1),                                  # 与 a 完全相同
        "f_c": rng.normal(size=(n_day, n_code)).reshape(-1),       # 与 a 独立
        "fwd1": rng.normal(0, 0.02, size=(n_day, n_code)).reshape(-1),
    })
    v = value_corr(f, ["a", "b", "c"])
    r = ls_returns(f, ["a", "b", "c"])
    rc = r.corr()
    checks = {
        "a.同因子相关=1": abs(v.loc["a", "b"] - 1.0) < 1e-9 and abs(rc.loc["a", "b"] - 1.0) < 1e-9,
        "b.独立因子|相关|<0.15": abs(v.loc["a", "c"]) < 0.15 and abs(rc.loc["a", "c"]) < 0.15,
        "c.聚类能把 a/b 并成一簇、c 另立": len(set(cluster(v, 0.7).values())) == 2
        and cluster(v, 0.7)["a"] == cluster(v, 0.7)["b"],
        "d.N_eff 在完全共线时≈1、独立时>2": neff(v.loc[["a", "b"], ["a", "b"]]) < 1.05
        and neff(pd.DataFrame(np.eye(3), index=list("abc"), columns=list("abc"))) > 2.9,
    }
    if verbose:
        for k, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
        print(f"  参考值：值相关 a-b={v.loc['a','b']:.4f} a-c={v.loc['a','c']:+.4f} | "
              f"收益相关 a-b={rc.loc['a','b']:.4f} a-c={rc.loc['a','c']:+.4f} | "
              f"N_eff(a,b)={neff(v.loc[['a', 'b'], ['a', 'b']]):.3f}")
    return all(checks.values())


# ---------------- 主流程 ----------------
def run(root: str, factors: list[str], out_dir: str) -> dict:
    df = M.load(os.path.join(root, "data", "raw"))
    bad = M.load_bad_returns(root)
    feat = M.build_features(df, bad)
    feat["date"] = pd.to_datetime(feat["date"])

    # 次日收益（多空组合用），并对跳变日置 NaN
    d2 = df.copy()
    d2["date"] = pd.to_datetime(d2["date"])
    d2 = d2.sort_values(["code", "date"])
    d2["fwd1"] = d2.groupby("code")["adj"].shift(-1) / d2["adj"] - 1.0
    if len(bad):
        b = bad[["code", "date"]].copy()
        b["date"] = pd.to_datetime(b["date"])
        b = b.drop_duplicates()
        key = pd.MultiIndex.from_frame(b)
        hit = pd.MultiIndex.from_arrays([d2["code"], d2["date"]]).isin(key)
        d2.loc[hit, "fwd1"] = np.nan
    feat = feat.merge(d2[["code", "date", "fwd1"]], on=["code", "date"], how="left")

    vc = value_corr(feat, factors)
    ls = ls_returns(feat, factors)
    rc = ls.corr()

    cl = cluster(rc, CUT)
    cl_v = cluster(vc, CUT)
    sens = {}
    for c in CUT_GRID:
        lab = cluster(rc, c)
        sens[f"|rho|>={c}"] = {"clusters": len(set(lab.values())),
                               "assign": {k: int(v) for k, v in lab.items()}}

    # 簇内代表 = |年均 IC| 最大者
    ys = {}
    for f in factors:
        ic = M.daily_ic(feat, f)
        ys[f] = M.yearly(ic)
        print(f"  {f:8s} 日IC {len(ic):5d} 天 | 年均值 "
              f"{float(ic.mean()) if len(ic) else float('nan'):+.4f}")

    groups: dict[int, list[str]] = {}
    for f, k in cl.items():
        groups.setdefault(int(k), []).append(f)
    reps = {}
    for k, mem in groups.items():
        best = max(mem, key=lambda x: abs(float(ys[x].mean())) if len(ys[x]) else 0.0)
        reps[k] = {"members": mem, "rep": best,
                   "mean_ic": round(float(ys[best].mean()), 5),
                   "max_abs_corr_in_cluster": round(float(
                       rc.loc[mem, mem].abs().to_numpy()[np.triu_indices(len(mem), 1)].max()
                   ) if len(mem) > 1 else 1.0, 4)}

    m = len(groups)
    alpha = 0.05 / m
    t_crit = float(stats.norm.ppf(1 - alpha / 2))

    n_ind = sum(1 for k in reps if M.judge(ys[reps[k]["rep"]])["selected"])
    rep_detail = {}
    for k in reps:
        j = M.judge(ys[reps[k]["rep"]])
        rep_detail[reps[k]["rep"]] = {"cluster": k, **j}

    report = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rows": int(len(feat)),
        "codes": int(feat["code"].nunique()),
        "date_min": str(feat["date"].min().date()),
        "date_max": str(feat["date"].max().date()),
        "ls_days": int(len(ls)),
        "xs_median": int(feat.groupby("date").size().median()),
        "cut": CUT,
        "cut_reason": "等权合成波动降幅=1-sqrt((1+rho)/2)；rho=0.7 时仅降 7.8%，"
                      "rho=0.5 降 13.4%，rho=0.3 降 19.4%，故 rho>=0.7 视为同一注",
        "value_corr": {a: {b: round(float(vc.loc[a, b]), 4) for b in factors} for a in factors},
        "ls_corr": {a: {b: round(float(rc.loc[a, b]), 4) for b in factors} for a in factors},
        "neff_ls": round(neff(rc), 3),
        "neff_value": round(neff(vc), 3),
        "cluster_ls": {k: int(v) for k, v in cl.items()},
        "cluster_value": {k: int(v) for k, v in cl_v.items()},
        "sensitivity": sens,
        "m_clusters": m,
        "alpha_bonferroni": alpha,
        "t_crit_two_sided": round(t_crit, 3),
        "representatives": rep_detail,
        "independent_pass": n_ind,
        "factors_passed_raw": int(sum(1 for f in factors if M.judge(ys[f])["selected"])),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "factor_corr.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    def mark(v: float) -> str:
        return f"{v:+.3f}" + ("*" if abs(v) >= CUT else "")

    lines = ["| 因子 | " + " | ".join(factors) + " |",
             "|" + "---|" * (len(factors) + 1)]
    for a in factors:
        lines.append(f"| {a} | " + " | ".join(mark(float(rc.loc[a, b])) for b in factors) + " |")
    md = ["# 因子相关性与簇划分", "",
          f"样本 {report['codes']} 只 / {report['rows']:,} 行 / {report['date_min']} ~ "
          f"{report['date_max']} / 日截面中位 {report['xs_median']} 只 / 多空日数 {report['ls_days']}",
          "", "## 多空组合收益相关（判定用，* 表示 |ρ|≥0.7）", ""] + lines
    lines2 = ["| 因子 | " + " | ".join(factors) + " |", "|" + "---|" * (len(factors) + 1)]
    for a in factors:
        lines2.append(f"| {a} | " + " | ".join(mark(float(vc.loc[a, b])) for b in factors) + " |")
    md += ["", "## 因子值秩相关（交叉验证）", ""] + lines2
    md += ["", f"## 簇划分（|ρ|≥{CUT}，average linkage）", ""]
    md += ["| 簇 | 成员 | 代表 | 代表年均IC | 簇内最大|ρ| |",
           "|---|---|---|---|---|"]
    for k in sorted(groups):
        md.append(f"| {k} | {' / '.join(groups[k])} | {reps[k]['rep']} | "
                  f"{reps[k]['mean_ic']:+.4f} | {reps[k]['max_abs_corr_in_cluster']:.3f} |")
    md += ["", f"- 簇数 m = **{m}**，独立下注数（特征值参与率）N_eff = **{report['neff_ls']}**",
           f"- Bonferroni：α=0.05/{m}={alpha:.4f}，双侧临界 |t| ≥ **{t_crit:.3f}**",
           f"- 按代表因子计，通过数 = **{n_ind}/{m}**（原始 5 因子口径为 "
           f"{report['factors_passed_raw']}/5）"]
    with open(os.path.join(out_dir, "factor_corr.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md[-6:]))
    print(f"\n已写 {out_dir}\\factor_corr.json 与 .md")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--factors", default=",".join(M.FACTORS))
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        ok = test_corr_selfcheck()
        print("自检全部通过" if ok else "自检未通过")
        return 0 if ok else 1
    run(a.root, [x.strip() for x in a.factors.split(",") if x.strip()], a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
