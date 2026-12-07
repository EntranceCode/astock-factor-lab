# -*- coding: utf-8 -*-
r"""size10 回撤压缩网格（预注册 config/prereg_derisk.json，含修正 A1 / A2）。

130 只样本：分散化 4 + 流动性门槛 3 + 波动率目标 1 = 8 格（停止线在此判定）
主库 1028 只：基线 1 + 行业约束 4 = 5 格（补充证据，不参与停止线）
决策统计量：100 次抽样中位数；通过还须 >=50% 抽样同时满足停止线。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402
import size_decomp as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "ext2005root")
MAIN = ROOT
COST_BP = 55.0
CAP = 20000.0
MIN_IND_N = 5
DRAWS = 100
SEED = 7
RECENT = ("2024-01-01", "2026-12-04")


def load(root: str, start: str, end: str):
    panel = S.build(os.path.join(root, "data", "raw"))
    ind = pd.read_csv(os.path.join(ROOT, "data", "state", "industry.csv"), dtype={"code": str})
    panel = panel.merge(ind[["code", "ind"]].drop_duplicates("code"), on="code", how="left")
    panel["ind"] = panel["ind"].fillna("未知")
    e = S.eligible(panel)
    return e[(e["date"] >= start) & (e["date"] <= end)]


class Pivots:
    def __init__(self, e: pd.DataFrame):
        self.codes = sorted(e["code"].unique())
        self.cidx = {c: i for i, c in enumerate(self.codes)}
        self.dates = pd.DatetimeIndex(sorted(e["date"].unique()))
        didx = {d: i for i, d in enumerate(self.dates)}
        nd, nc = len(self.dates), len(self.codes)
        self.r = np.full((nd, nc), np.nan)
        self.f = np.full((nd, nc), np.nan)
        self.price = np.full((nd, nc), np.nan)
        self.amt = np.full((nd, nc), np.nan)
        self.amtp = np.full((nd, nc), np.nan)
        di = e["date"].map(didx).to_numpy()
        ci = e["code"].map(self.cidx).to_numpy()
        self.r[di, ci] = e["r_hold"].to_numpy()
        self.f[di, ci] = e["f_size"].to_numpy()
        self.price[di, ci] = e["next_open"].to_numpy()
        self.amt[di, ci] = e["raw_amount"].to_numpy()
        for i in range(nd):
            row = self.amt[i]
            ok = ~np.isnan(row)
            if ok.sum():
                self.amtp[i, ok] = pd.Series(row[ok]).rank(pct=True).to_numpy()
        self.year_first = {}
        dense = np.array([(~np.isnan(self.f[i]) & ~np.isnan(self.r[i])).sum() >= M.MIN_XS
                          for i in range(len(self.dates))])
        for i, d in enumerate(self.dates):
            y = d.year
            if y in self.year_first:
                continue
            # 修正 A3：换仓日取当年第一个截面足够宽的交易日，而非日历首日
            if dense[i]:
                self.year_first[y] = i
        self.ind = e.drop_duplicates("code").set_index("code")["ind"].reindex(self.codes).to_numpy()
        self.rebal_idx = set(self.year_first.values())

    def pool(self, i, illiq_tail, price_cap, rank_mode):
        f = self.f[i]
        ok = ~np.isnan(f) & ~np.isnan(self.r[i])
        if ok.sum() < M.MIN_XS:
            return np.array([], dtype=int)
        idx = np.where(ok)[0]
        fv = f[idx]
        if rank_mode == "industry_neutral":
            ind = self.ind[idx]
            s = pd.Series(fv, index=ind)
            cnt = s.groupby(level=0).transform("size")
            rk = s.groupby(level=0).rank(pct=True)
            keep = (cnt >= MIN_IND_N).to_numpy()
            idx, rk = idx[keep], rk.to_numpy()[keep]
            if len(idx) < M.MIN_XS:
                return np.array([], dtype=int)
            lab = pd.qcut(pd.Series(rk), 5, labels=False, duplicates="drop")
            if pd.Series(lab).nunique() < 5:
                return np.array([], dtype=int)
            q = idx[np.asarray(lab) == 4]
        else:
            lab = pd.qcut(pd.Series(fv), 5, labels=False, duplicates="drop")
            if pd.Series(lab).nunique() < 5:
                return np.array([], dtype=int)
            q = idx[np.asarray(lab) == 4]
        amt = self.amt[i, q]
        q = q[amt > np.nanquantile(amt, illiq_tail)]
        q = q[np.nan_to_num(self.price[i, q], nan=0.0) <= price_cap]
        return q


def simulate(pv, cfg, draws=DRAWS, seed=SEED):
    out, first_picks = [], {}
    for k in range(draws):
        rng = np.random.default_rng(seed + k)
        held, rets, picks = [], np.zeros(len(pv.dates)), {}
        for i in range(len(pv.dates)):
            if i in pv.rebal_idx:
                q = pv.pool(i, cfg["illiq_tail"], cfg["price_cap"], cfg["rank_mode"])
                held = []
                if len(q):
                    order = q.copy()
                    rng.shuffle(order)
                    inds = pv.ind[order]
                    cnt = {}
                    for pos, c in enumerate(order):
                        key = inds[pos]
                        if cnt.get(key, 0) >= cfg["max_per_ind"]:
                            continue
                        held.append(c)
                        cnt[key] = cnt.get(key, 0) + 1
                        if len(held) >= cfg["n_hold"]:
                            break
                    picks[i] = list(held)
            if held:
                v = pv.r[i, held]
                v = v[~np.isnan(v)]
                rets[i] = float(v.mean()) if len(v) else 0.0
        s = pd.Series(rets, index=pv.dates)
        cost = pd.Series(0.0, index=s.index)
        for y, i in pv.year_first.items():
            cost.iloc[i] = COST_BP / 1e4
        out.append(s - cost)
        if k == 0:
            first_picks = picks
    return out, first_picks


def mdd(s):
    c = np.cumprod(1 + s.to_numpy())
    return float((c / np.maximum.accumulate(c) - 1).min())


def win_metrics(s, a=None, b=None):
    if a:
        s = s[(s.index >= a) & (s.index <= b)]
    if len(s) == 0:
        return {}
    return {"days": int(len(s)), "ann": S.ann(s), "sharpe": S.sharpe(s), "max_dd": round(mdd(s), 4)}


def coverage_of(pv, picks, n_hold):
    tot = hit = 0
    budget = CAP / n_hold
    for i, pick in picks.items():
        p = pv.price[i, pick]
        p = p[~np.isnan(p)]
        tot += len(p)
        hit += int((p * 100 <= budget).sum())
    return round(hit / tot, 4) if tot else 0.0


def turnover_of(picks, n_hold):
    ys = sorted(picks)
    rates = [len(set(picks[b]) - set(picks[a])) / max(len(picks[a]), 1) for a, b in zip(ys[:-1], ys[1:])]
    return round(float(np.mean(rates)) * 100, 1) if rates else 0.0


def summarize(draws, cfg, pv, picks, n_hold):
    sh = np.array([S.sharpe(s) for s in draws if S.sharpe(s)], float)
    dd = np.array([mdd(s) for s in draws], float)
    an = np.array([S.ann(s) for s in draws if S.ann(s)], float)
    ms = pd.concat(draws, axis=1).mean(axis=1)
    yr = {}
    for y, sub in ms.groupby(ms.index.year):
        if len(sub) >= 100:
            yr[int(y)] = {"ann_net": S.ann(sub), "sharpe": S.sharpe(sub)}
    return {"cfg": cfg,
            "median": {"sharpe": round(float(np.median(sh)), 3), "max_dd": round(float(np.median(dd)), 4),
                       "ann_net": round(float(np.median(an)), 4)},
            "p10": {"sharpe": round(float(np.percentile(sh, 10)), 3), "max_dd": round(float(np.percentile(dd, 10)), 4)},
            "p90": {"sharpe": round(float(np.percentile(sh, 90)), 3), "max_dd": round(float(np.percentile(dd, 90)), 4)},
            "mean_series": win_metrics(ms),
            "recent": win_metrics(ms, *RECENT),
            "y2026": yr.get(2026),
            "by_year": yr,
            "coverage": coverage_of(pv, picks, n_hold),
            "turnover_pct": turnover_of(picks, n_hold),
            "empty_rebal": sum(1 for i in pv.rebal_idx if i not in picks)}


def dd_detail(pv, picks, series):
    c = np.cumprod(1 + series.to_numpy())
    ddser = c / np.maximum.accumulate(c) - 1
    t = int(np.argmin(ddser))
    p = int(np.argmax(c[: t + 1]))
    lo, hi = p, t
    liq, inds_share, max_share, nmid = [], {}, [], []
    for i in range(lo, hi + 1):
        pk = picks.get(max([j for j in picks if j <= i], default=-1), [])
        if not pk:
            continue
        lp = pv.amtp[i, pk]
        lp = lp[~np.isnan(lp)]
        if len(lp):
            liq.append(float(np.median(lp)))
        nmid.append(len(pk))
        for c_ in pk:
            k = pv.ind[c_]
            inds_share[k] = inds_share.get(k, 0) + 1
        cnt = pd.Series([pv.ind[c_] for c_ in pk]).value_counts()
        max_share.append(int(cnt.iloc[0]) / len(pk))
    tot = sum(inds_share.values()) or 1
    top = sorted(inds_share.items(), key=lambda kv: -kv[1])[:5]
    return {"peak": str(series.index[p].date()), "trough": str(series.index[t].date()),
            "dd": round(float(ddser[t]), 4), "calendar_days": int((series.index[t] - series.index[p]).days),
            "recovery": None,
            "median_liquidity_pct_of_holdings": round(float(np.median(liq)), 4) if liq else None,
            "max_single_industry_share": round(float(np.mean(max_share)), 3) if max_share else None,
            "top_industries": [(k, round(v / tot, 3)) for k, v in top],
            "avg_holdings": round(float(np.mean(nmid)), 1) if nmid else None}


def run_ext():
    e = load(EXT, "2005-01-01", "2026-12-04")
    pv = Pivots(e)
    print(f"[130只] {len(pv.dates)} 日 × {len(pv.codes)} 只，换仓日 {len(pv.rebal_idx)}", flush=True)
    BASE = {"n_hold": 10, "illiq_tail": 0.20, "max_per_ind": 2, "price_cap": 20.0,
            "rank_mode": "market", "name": "基线 N10/illiq20/≤2/全市场"}
    cells = [dict(BASE)]
    for n in (15, 20, 30):
        cells.append({**BASE, "n_hold": n, "name": f"N{n} 分散化"})
    for t in (0.30, 0.40):
        cells.append({**BASE, "illiq_tail": t, "name": f"illiq 尾 {int(t*100)}%"})
    res = {"window": ["2005-01-01", "2026-12-04"], "cells": [], "baseline": None}
    for c in cells:
        draws, picks = simulate(pv, c)
        r = summarize(draws, c, pv, picks, c["n_hold"])
        r["draws_pass"] = int(sum(1 for s in draws if (S.sharpe(s) or -9) >= 0 and mdd(s) >= -0.25))
        res["cells"].append(r)
        if c is cells[0]:
            res["baseline"] = r
            res["dd_analysis"] = dd_detail(pv, picks, pd.concat(draws, axis=1).mean(axis=1))
        print(f"{c['name']:26s} 夏普 {r['median']['sharpe']:+.3f} 回撤 {r['median']['max_dd']:.2%} "
              f"年化 {r['median']['ann_net']:+.2%} 覆盖 {r['coverage']:.0%} 换手 {r['turnover_pct']}%", flush=True)
    # 波动率目标
    draws, picks = simulate(pv, BASE)
    outs = []
    for s in draws:
        vol = s.rolling(60).std().shift(1) * np.sqrt(242)
        w = (0.15 / vol).clip(upper=1.0).fillna(0.0)
        outs.append(s * w)
    vt = summarize(outs, {**BASE, "name": "基线+60日波动率目标15%"}, pv, picks, BASE["n_hold"])
    vt["mean_exposure"] = round(float(np.mean([((0.15 / (s.rolling(60).std().shift(1) * np.sqrt(242)))
                                                .clip(upper=1.0).fillna(0.0)).mean() for s in draws])), 3)
    vt["draws_pass"] = int(sum(1 for s in outs if (S.sharpe(s) or -9) >= 0 and mdd(s) >= -0.25))
    res["vol_target"] = vt
    print(f"{'基线+波动率目标':26s} 夏普 {vt['median']['sharpe']:+.3f} 回撤 {vt['median']['max_dd']:.2%} "
          f"年化 {vt['median']['ann_net']:+.2%} 仓位 {vt['mean_exposure']:.2f}", flush=True)

    b = res["baseline"]["median"]
    passed = []
    for r in res["cells"] + [vt]:
        ok = (r["median"]["max_dd"] >= -0.25) and (r["median"]["sharpe"] >= b["sharpe"]) and r["draws_pass"] >= 50
        r["pass_stopline"] = bool(ok)
        if ok:
            passed.append(r["cfg"]["name"])
    res["stop_line"] = {"baseline_sharpe": b["sharpe"], "baseline_dd": b["max_dd"],
                        "n_cells": len(res["cells"]) + 1, "passed": passed,
                        "verdict": "可持有" if passed else "不可持有"}
    return res


def run_main():
    e = load(MAIN, "2015-01-01", "2026-12-04")
    pv = Pivots(e)
    print(f"[主库] {len(pv.dates)} 日 × {len(pv.codes)} 只，换仓日 {len(pv.rebal_idx)}", flush=True)
    BASE = {"n_hold": 10, "illiq_tail": 0.20, "max_per_ind": 2, "price_cap": 20.0,
            "rank_mode": "market", "name": "主库基线 N10/illiq20/≤2/全市场"}
    cells = [dict(BASE)]
    for n in (10, 20):
        for mi in (1, 2):
            cells.append({**BASE, "n_hold": n, "max_per_ind": mi, "rank_mode": "industry_neutral",
                          "name": f"行业内 N{n}/行业≤{mi}"})
    res = {"window": ["2015-01-01", "2026-12-04"], "cells": [], "note": "补充证据，不参与停止线"}
    for c in cells:
        draws, picks = simulate(pv, c)
        r = summarize(draws, c, pv, picks, c["n_hold"])
        res["cells"].append(r)
        print(f"{c['name']:26s} 夏普 {r['median']['sharpe']:+.3f} 回撤 {r['median']['max_dd']:.2%} "
              f"年化 {r['median']['ann_net']:+.2%} 覆盖 {r['coverage']:.0%} 空仓换仓 {r['empty_rebal']}", flush=True)
    b = res["cells"][0]["median"]
    res["baseline"] = res["cells"][0]
    out = []
    for r in res["cells"][1:]:
        out.append({"name": r["cfg"]["name"], "dd_delta": round(r["median"]["max_dd"] - b["max_dd"], 4),
                    "sharpe_delta": round(r["median"]["sharpe"] - b["sharpe"], 3),
                    "ann_delta": round(r["median"]["ann_net"] - b["ann_net"], 4)})
    res["deltas_vs_baseline"] = out
    return res


def main():
    json.load(open(os.path.join(ROOT, "config", "prereg_derisk.json"), encoding="utf-8"))
    res = {"prereg": "config/prereg_derisk.json", "draws": DRAWS, "cost_bp": COST_BP,
           "recent_window": list(RECENT), "ext": run_ext(), "main": run_main()}
    p = os.path.join(ROOT, "reports", "derisk_size10.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n停止线（130只全历史）：{res['ext']['stop_line']['verdict']} / 通过 {res['ext']['stop_line']['passed'] or '无'}")
    print(f"已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
