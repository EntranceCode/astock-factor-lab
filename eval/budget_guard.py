# -*- coding: utf-8 -*-
r"""搜索预算闸门：任何搜索类调用前必须先过这里，超限直接抛异常退出。

设计要点（针对"搜索空间与门禁互相抵消"这个真实缺陷）：
1. 预算来自 config/search_budget.json，不在代码里写死；文件缺失或字段缺失即报错。
2. 校验发生在**调用之前**：guarded() 先 check，再执行；不对执行结果做事后补检。
3. 超限一律 raise，不返回 False、不降级、不打警告后继续。
4. 每次放行/拦截都写 ledger（config/search_ledger.jsonl），可事后核对"门禁真的拦过"。

用法：
  & $py "$root\eval\budget_guard.py" --selfcheck
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config", "search_budget.json")
LEDGER = os.path.join(ROOT, "config", "search_ledger.jsonl")

REQUIRED = ("max_operators", "max_depth", "max_rounds", "max_candidates", "m_ceiling")
# 请求字段 -> 配置字段
MAP = {
    "operators": "max_operators",
    "depth": "max_depth",
    "rounds": "max_rounds",
    "candidates": "max_candidates",
    "m": "m_ceiling",
}


class BudgetError(RuntimeError):
    """配置本身不合法。"""


class BudgetExceeded(RuntimeError):
    """请求超预算，必须终止。"""


def load_cfg(path: str = CFG_PATH) -> dict:
    if not os.path.exists(path):
        raise BudgetError(f"预算配置不存在：{path}")
    cfg = json.load(open(path, encoding="utf-8"))
    for k in REQUIRED:
        if k not in cfg:
            raise BudgetError(f"预算配置缺字段 {k}")
        v = cfg[k]
        if not isinstance(v, int) or v <= 0:
            raise BudgetError(f"预算字段 {k} 非法：{v!r}（必须为正整数）")
    return cfg


def _log(rec: dict) -> None:
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def check(operators: int | None = None, depth: int | None = None, rounds: int | None = None,
          candidates: int | None = None, m: int | None = None, cfg: dict | None = None,
          call: str = "", log: bool = True) -> dict:
    """校验请求；任何越界抛 BudgetExceeded（一次报全部越界项，不逐条重试）。"""
    cfg = cfg or load_cfg()
    req = {"operators": operators, "depth": depth, "rounds": rounds,
           "candidates": candidates, "m": m}
    bad = []
    for name, val in req.items():
        if val is None:
            continue
        if not isinstance(val, int) or val < 0:
            raise BudgetExceeded(f"{name} 必须是非负整数，收到 {val!r}")
        cap = cfg[MAP[name]]
        if val > cap:
            bad.append(f"{name}={val} > 上限 {cap}（配置项 {MAP[name]}）")
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "call": call,
           "req": {k: v for k, v in req.items() if v is not None},
           "verdict": "blocked" if bad else "pass", "violations": bad}
    if log:
        _log(rec)
    if bad:
        raise BudgetExceeded("搜索预算超限，已终止：\n  " + "\n  ".join(bad))
    return rec


def guarded(fn, *, operators=None, depth=None, rounds=None, candidates=None, m=None,
            call: str = "", cfg: dict | None = None, log: bool = True):
    """先校验再执行。校验不过 -> fn 一次都不会被调用（这是"门禁真的在位"的直接证据）。"""
    check(operators=operators, depth=depth, rounds=rounds, candidates=candidates, m=m,
          cfg=cfg, call=call or getattr(fn, "__name__", "search"), log=log)
    return fn()


def assert_m_by_clusters(m_basis: str, m: int) -> None:
    """m 只能按共线簇给，不许按因子个数给。"""
    if m_basis not in ("clusters", "cluster", "簇"):
        raise BudgetExceeded(f"m 必须按共线簇申报，收到 basis={m_basis!r}；"
                             f"按因子个数申报会低估多重检验")


# ---------------- 自检 ----------------
def test_selfcheck(verbose: bool = True) -> bool:
    cfg = load_cfg()
    calls = {"n": 0}

    def fake_search():
        calls["n"] += 1
        return "SEARCH_RAN"

    def must_raise(label: str, fn) -> bool:
        try:
            fn()
        except (BudgetExceeded, BudgetError):
            return True
        except Exception:  # noqa: BLE001
            return False
        return False

    res = {}
    # 阴性对照：合法请求必须放行，且 fn 真的被执行
    guarded(fake_search, operators=24, depth=5, rounds=20, candidates=50, m=4,
            call="selfcheck-valid", cfg=cfg, log=False)
    res["a.合法请求放行且真的执行"] = (calls["n"] == 1)

    # 阳性对照：m=50 必须抛错，且 fn 不得被执行
    before = calls["n"]
    ok_m = must_raise("m=50", lambda: guarded(fake_search, m=50, call="selfcheck-m50",
                                              cfg=cfg, log=False))
    res["b.m=50 抛错"] = ok_m and calls["n"] == before

    # 阳性对照：depth=6 必须抛错，且 fn 不得被执行
    ok_d = must_raise("depth=6", lambda: guarded(fake_search, depth=6, call="selfcheck-d6",
                                                 cfg=cfg, log=False))
    res["c.depth=6 抛错"] = ok_d and calls["n"] == before

    # 阳性对照：其余三项各自越界也要抛
    res["d.operators/candidates/rounds 越界均抛"] = all(
        must_raise(k, lambda k=k, v=v: guarded(fake_search, **{k: v}, call=f"selfcheck-{k}",
                                               cfg=cfg, log=False))
        for k, v in (("operators", 25), ("candidates", 51), ("rounds", 21)))

    # 阳性对照：按因子个数申报 m 必须被拒
    res["e.m 按因子数申报被拒"] = must_raise("m-basis", lambda: assert_m_by_clusters("factors", 5))

    # 配置缺失必须报错（不能默认放行）
    res["f.配置缺失报错而非放行"] = must_raise(
        "cfg-missing", lambda: load_cfg(os.path.join(ROOT, "config", "_no_such.json")))

    # 边界：等于上限必须放行（不许把 <= 写成 <）
    n0 = calls["n"]
    guarded(fake_search, operators=24, depth=5, rounds=20, candidates=50, m=4,
            call="selfcheck-edge", cfg=cfg, log=False)
    res["g.恰等于上限放行"] = calls["n"] == n0 + 1

    if verbose:
        for k, v in res.items():
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
        print(f"  配置：{ {k: cfg[k] for k in REQUIRED} }")
    return all(res.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        ok = test_selfcheck()
        print("自检全部通过" if ok else "自检未通过")
        return 0 if ok else 1
    cfg = load_cfg()
    print(json.dumps(cfg, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
