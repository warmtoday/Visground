"""离线计算 inconsistency_rate：从 outputs/predictions.jsonl 读预测，
对比结论句（"Therefore, the answer is (X)."）中的字母与 final_answer 字母。
用法：python3 tools/calc_inconsistency.py outputs/predictions.jsonl
"""
import json
import re
import sys


def letter(s):
    s = (s or "").strip()
    if re.fullmatch(r"\(?([A-J])\)?\.?", s):
        return s.strip("().").upper()[:1]
    m = re.search(r"answer is\s*\(?([A-J])\b", s) or \
        re.search(r"[Ff]inal answer\s*[:：]?\s*\(?([A-J])\b", s)
    return m.group(1) if m else None


path = sys.argv[1] if len(sys.argv) > 1 else "outputs/predictions.jsonl"
rows = [json.loads(l) for l in open(path)]
n = inc = 0
for r in rows:
    fa = letter(r.get("final_answer")) or letter(r.get("pred"))
    concl = None
    for ln in reversed(r.get("rationale") or []):
        if "answer is" in ln:
            concl = letter(ln)
            break
    if concl and fa:
        n += 1
        if concl != fa:
            inc += 1
out = {"total": len(rows), "counted": n,
       "inconsistency_rate": round(inc / n * 100, 2) if n else None}
print(json.dumps(out, ensure_ascii=False, indent=2))
