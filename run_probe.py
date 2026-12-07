# -*- coding: utf-8 -*-
"""环0 入口：采集 -> 闸门 -> IC -> 报告。任一步失败即停，不静默继续。

用法：
  & $py "$root\run_probe.py"                       # 只跑闸门 + IC（数据已采）
  & $py "$root\run_probe.py" --collect --sample 240 --seed 42
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def step(name: str, cmd: list[str]) -> int:
    print(f"\n===== {name} =====", flush=True)
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"[{name}] 失败 exit={r.returncode}", flush=True)
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--sample", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.collect:
        if step("采集", [PY, os.path.join(ROOT, "collect", "collect.py"),
                        "--sample", str(a.sample), "--seed", str(a.seed)]) != 0:
            return 1

    if step("完整性闸门", [PY, os.path.join(ROOT, "store", "check.py")]) != 0:
        return 1

    if step("指标自检", [PY, os.path.join(ROOT, "eval", "ic.py"), "--selfcheck"]) != 0:
        print("自检未通过，拒绝产出 IC 报告")
        return 1

    if step("IC 探针", [PY, os.path.join(ROOT, "eval", "ic.py")]) != 0:
        return 1
    print("\n完成：reports/ic_probe.json + reports/ic_probe.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
