# -*- coding: utf-8 -*-
import json
R = r"D:\vscode\A股量化系统设计\reports"
def show(n, maxlen=1200):
    d = json.load(open(R + "\\" + n, encoding="utf-8"))
    s = json.dumps(d, ensure_ascii=False)
    print("=====", n, len(s))
    print(s[:maxlen])
    print()
show("ic_probe.json", 2600)
show("ic_compare.json", 1800)
show("backtest.json", 1500)
