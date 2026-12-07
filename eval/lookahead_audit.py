# -*- coding: utf-8 -*-
r"""前视审计器：截断对比法。

判据（硬）：对任一切点 T，只用 date<=T 的数据算出的因子值，必须与用全量数据算出的
同一 (code, T) 因子值**逐值相等**，容差 0。任何不相等即为前视。

为什么用截断而不是"看一眼公式"：公式审计靠人读，漏一个 shift(-1) 就全盘皆输；
截断对比是可执行的客观判据，且能扫任意算子 / 任意切点 / 任意票。

阳性对照（验收锚点）：`mom20_bad`（原式 adj.shift(-1)/adj.shift(21)-1）必须 FAIL，
`mom20`（修正式 adj/adj.shift(20)-1）必须 PASS。跑不出这个对照，说明审计器本身是假的。

用法：
  & $py "$root\eval\lookahead_audit.py" --selfcheck
  & $py "$root\eval\lookahead_audit.py" --codes-file data\state\universe_240_42.json --cutoffs 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 待审配方 = ic.py 的真实配方 + 已知有问题的变体（阳性对照）
BAD_RECIPE = {
    "mom20_bad": lambda adj, ret1, turn, amount: adj.shift(-1) / adj.shift(21) - 1.0,
}
AUDIT_RECIPE = dict(M.FACTOR_RECIPE)
AUDIT_RECIPE.update(BAD_RECIPE)


def load_trunc(raw_dir: str, codes: list[str] | None, cutoff) -> pd.DataFrame:
    df = M.load(raw_dir, codes)
    df["date"] = pd.to_datetime(df["date"])
    if cutoff is None:
        return df
    return df[df["date"] <= pd.Timestamp(cutoff)].reset_index(drop=True)


def audit_one(raw_dir: str, codes: list[str] | None, factor: str, cutoffs: list[str],
              full: pd.DataFrame | None = None) -> dict:
    """对单个因子在若干切点上做截断对比，返回逐切点明细。"""
    fcol = f"f_{factor}"
    if full is None:
        full = M.build_features(load_trunc(raw_dir, codes, None), pd.DataFrame(), AUDIT_RECIPE, filter_tradable=False)
        full["date"] = pd.to_datetime(full["date"])
    det = []
    for T in cutoffs:
        T = pd.Timestamp(T)
        tr = M.build_features(load_trunc(raw_dir, codes, T), pd.DataFrame(), AUDIT_RECIPE, filter_tradable=False)
        tr["date"] = pd.to_datetime(tr["date"])
        a = full.loc[full["date"] == T, ["code", fcol]].set_index("code")[fcol]
        b = tr.loc[tr["date"] == T, ["code", fcol]].set_index("code")[fcol]
        codes_a, codes_b = set(a.index), set(b.index)
        same_set = codes_a == codes_b
        al = a.reindex(sorted(codes_a & codes_b))
        bl = b.reindex(sorted(codes_a & codes_b))
        both_nan = al.isna() & bl.isna()
        one_nan = al.isna() ^ bl.isna()
        valid = ~both_nan & ~one_nan
        diff = (al[valid] - bl[valid]).abs()
        n_bad = int(one_nan.sum()) + int((diff > 0).sum()) + (0 if same_set else 1)
        det.append({"cutoff": str(T.date()), "codes_full": len(codes_a), "codes_trunc": len(codes_b),
                    "same_code_set": same_set, "compared": int(valid.sum()),
                    "one_side_nan": int(one_nan.sum()),
                    "max_abs_diff": (float(diff.max()) if len(diff) else 0.0),
                    "mismatch": n_bad})
    total_bad = sum(x["mismatch"] for x in det)
    total_nan = sum(x["one_side_nan"] for x in det)
    return {"factor": factor, "verdict": "PASS" if total_bad == 0 else "FAIL",
            "n_cutoffs": len(det), "mismatches": total_bad, "nan_mismatches": total_nan,
            "max_abs_diff": max((x["max_abs_diff"] for x in det), default=0.0),
            "detail": det}


def pick_cutoffs(raw_dir: str, codes: list[str] | None, n: int) -> list[str]:
    """在样本实际交易日里等距取切点（避开序列末尾，末尾 shift(-1) 天然是 NaN 会掩盖问题）。"""
    df = M.load(raw_dir, codes)
    dates = pd.to_datetime(pd.Series(sorted(df["date"].unique())))
    dates = dates.iloc[: int(len(dates) * 0.9)]
    idx = np.linspace(40, len(dates) - 40, n).astype(int)
    return [str(dates.iloc[i].date()) for i in idx]


def run(raw_dir: str, codes: list[str] | None, factors: list[str], n_cut: int,
        out_dir: str) -> dict:
    cutoffs = pick_cutoffs(raw_dir, codes, n_cut)
    print(f"切点 {cutoffs}")
    full = M.build_features(load_trunc(raw_dir, codes, None), pd.DataFrame(), AUDIT_RECIPE, filter_tradable=False)
    full["date"] = pd.to_datetime(full["date"])
    rows = []
    for f in factors:
        r = audit_one(raw_dir, codes, f, cutoffs, full)
        rows.append(r)
        print(f"  {f:10s} {r['verdict']:4s} 切点 {r['n_cutoffs']} 不一致 {r['mismatches']} "
              f"最大差 {r['max_abs_diff']:.6g}")
    out = {"generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
           "method": "截断对比: factor(date<=T) vs factor(全量) 在同一 T 上逐值相等，容差 0",
           "cutoffs": cutoffs, "factors": rows,
           "verdict": {r["factor"]: r["verdict"] for r in rows}}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "lookahead_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    md = ["# 算子前视审计（截断对比法）", "",
          f"判据：任一切点 T，用 `date<=T` 数据算的因子值必须与全量数据在同一 (code,T) 上"
          f"逐值相等，容差 0。切点 {len(cutoffs)} 个：{cutoffs[0]} ~ {cutoffs[-1]}", "",
          "| 算子 | 判定 | 切点数 | 不一致值数 | 其中单侧 NaN | 值对比最大绝对差 |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['factor']}` | **{r['verdict']}** | {r['n_cutoffs']} | "
                  f"{r['mismatches']} | {r['nan_mismatches']} | {r['max_abs_diff']:.6g} |")
    md += ["", "## 逐切点明细（不一致数）", "",
           "| 切点 | " + " | ".join(r["factor"] for r in rows) + " |",
           "|" + "---|" * (len(rows) + 1)]
    for i, c in enumerate(cutoffs):
        md.append(f"| {c} | " + " | ".join(str(rows[j]["detail"][i]["mismatch"])
                                           for j in range(len(rows))) + " |")
    with open(os.path.join(out_dir, "lookahead_audit.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"\n已写 {out_dir}\\lookahead_audit.json 与 .md")
    return out


def test_selfcheck(n_codes: int = 30) -> bool:
    """验收锚点：mom20_bad 必须 FAIL，mom20 必须 PASS。"""
    codes = json.load(open(os.path.join(ROOT, "data", "state", "universe_1000_437.json"),
                           encoding="utf-8"))[:n_codes]
    raw = os.path.join(ROOT, "data", "raw")
    cutoffs = pick_cutoffs(raw, codes, 3)
    full = M.build_features(load_trunc(raw, codes, None), pd.DataFrame(), AUDIT_RECIPE,
                            filter_tradable=False)
    full["date"] = pd.to_datetime(full["date"])
    bad = audit_one(raw, codes, "mom20_bad", cutoffs, full)
    good = audit_one(raw, codes, "mom20", cutoffs, full)
    checks = {
        "a.阳性对照 mom20_bad 报 FAIL": bad["verdict"] == "FAIL" and bad["mismatches"] > 0,
        "b.修正后 mom20 报 PASS": good["verdict"] == "PASS" and good["mismatches"] == 0,
        "c.两者判定必须不同（否则审计器无区分力）": bad["verdict"] != good["verdict"],
    }
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"  mom20_bad 不一致 {bad['mismatches']} 个（最大差 {bad['max_abs_diff']:.6g}）；"
          f"mom20 不一致 {good['mismatches']} 个")
    return all(checks.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--codes-file", default=os.path.join(ROOT, "data", "state", "universe_240_42.json"))
    ap.add_argument("--factors", default=",".join(list(M.FACTOR_RECIPE) + list(BAD_RECIPE)))
    ap.add_argument("--cutoffs", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        ok = test_selfcheck()
        print("自检全部通过" if ok else "自检未通过")
        return 0 if ok else 1
    codes = json.load(open(a.codes_file, encoding="utf-8")) if a.codes_file else None
    run(os.path.join(a.root, "data", "raw"), codes,
        [x.strip() for x in a.factors.split(",") if x.strip()], a.cutoffs, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
