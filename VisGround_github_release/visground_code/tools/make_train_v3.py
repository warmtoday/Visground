"""生成 v3 训练数据：在每条结构化 rationale 末尾追加固定结论步骤
"Therefore, the answer is (X)."，使学生学会输出可程序化校验的结论句。
用法：python3 tools/make_train_v3.py data/train_set.jsonl data/train_set_v3.jsonl
"""
import json
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "data/train_set.jsonl"
dst = sys.argv[2] if len(sys.argv) > 2 else "data/train_set_v3.jsonl"
n = 0
with open(src) as f, open(dst, "w") as g:
    for line in f:
        r = json.loads(line)
        ga = str(r.get("teacher_answer") or r.get("gold_answer")).strip().upper()[:1]
        rat = r["rationale"]
        tail = {"step": len(rat) + 1,
                "text": f"Therefore, the answer is ({ga}).",
                "entities": [],
                "conclusion": f"({ga})"}
        if not any("Therefore, the answer is" in json.dumps(st, ensure_ascii=False)
                   for st in rat):
            rat = rat + [tail]
        r["rationale"] = rat
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
print("wrote", n, "->", dst)
