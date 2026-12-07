# -*- coding: utf-8 -*-
import json
R = r"D:\vscode\A股量化系统设计\reports"
d = json.load(open(R + r"\ext_compare.json", encoding="utf-8"))
print("ext_compare keys:", list(d.keys()))
print("windows:", json.dumps(d["windows"], ensure_ascii=False)[:600])
for k in d:
    if k not in ("windows", "xs_width_by_year"):
        print(k, "->", json.dumps(d[k], ensure_ascii=False)[:500])
print("has yearly_ic:", "yearly_ic" in d)
b = json.load(open(R + r"\backtest.json", encoding="utf-8"))
for f in b["results"]:
    q = b["results"][f]["quintiles"]
    print(f, {k: round(v["ann_gross"], 4) for k, v in q.items()})
print("costs keys rev5:", list(b["results"]["rev5"]["costs"].keys()))
print("rev5 20bp lo:", json.dumps(b["results"]["rev5"]["costs"].get("20", {}), ensure_ascii=False)[:400])
print("size 20bp lo:", json.dumps(b["results"]["size"]["costs"].get("20", {}), ensure_ascii=False)[:400])
print("rev5_weekly:", json.dumps(json.load(open(R + r"\rev5_weekly.json", encoding="utf-8")), ensure_ascii=False))
cc = json.load(open(R + r"\capital_check.json", encoding="utf-8"))
print("capital tiers:", json.dumps(cc["tiers"]["10"], ensure_ascii=False)[:500])
