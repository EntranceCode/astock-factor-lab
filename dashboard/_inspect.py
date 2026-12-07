# -*- coding: utf-8 -*-
import json, os, glob
R = r"D:\vscode\A股量化系统设计\reports"
for p in sorted(glob.glob(os.path.join(R, "*.json"))):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as ex:
        print(os.path.basename(p), "ERR", ex); continue
    def walk(o, pre="", depth=0):
        out = []
        if depth > 2: return out
        if isinstance(o, dict):
            for k, v in list(o.items())[:12]:
                if isinstance(v, (dict, list)):
                    out += walk(v, pre + "." + str(k), depth + 1)
                else:
                    out.append(pre + "." + str(k))
        elif isinstance(o, list):
            out.append(pre + f"[list n={len(o)}]")
        return out
    print("==", os.path.basename(p), round(os.path.getsize(p)/1024, 1), "KB")
    print("   ", " ".join(walk(d)[:24]))
