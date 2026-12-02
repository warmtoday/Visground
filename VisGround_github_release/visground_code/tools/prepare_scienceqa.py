"""第一期数据准备：ScienceQA -> VisGround 格式。

功能：
1. 通过 HuggingFace datasets 下载 ScienceQA（国内自动走 hf-mirror 镜像）；
2. 只保留"带图片"的样本（VisGround 需要图像证据）；
3. 把题目+选项拼成 question 文本，答案转成字母（A/B/C/...）；
4. 图片落盘到 data/scienceqa/images/，生成两个文件：
   - data/benchmark_train.jsonl  （train split，训练池，供阶段 1 教师生成）
   - data/eval_set.jsonl         （test split，评测集）

用法（在 visground_code 目录下）：
    source .venv/bin/activate
    export HF_ENDPOINT=https://hf-mirror.com
    pip install datasets
    python tools/prepare_scienceqa.py                 # 全量
    python tools/prepare_scienceqa.py --limit 200     # 先小规模试跑
"""
import argparse
import json
import os
from pathlib import Path

LETTERS = "ABCDEFGHIJ"


def convert_split(ds, img_dir: Path, limit=None):
    rows = []
    for i, ex in enumerate(ds):
        if limit and len(rows) >= limit:
            break
        if ex.get("image") is None:      # 只要带图的题
            continue
        choices = ex.get("choices") or []
        ans_idx = ex.get("answer")
        if ans_idx is None or ans_idx >= len(choices):
            continue
        # 题干 + 选项拼成完整问题
        opts = "\n".join(f"({LETTERS[k]}) {c}" for k, c in enumerate(choices))
        question = ex["question"].strip()
        if ex.get("hint"):
            question = ex["hint"].strip() + "\n" + question
        question = f"{question}\nOptions:\n{opts}\nAnswer with a single letter."
        # 图片落盘
        img_name = f"{ex['id'] if ex.get('id') else f'{ds.split}_{i}'}.png"
        img_path = img_dir / img_name
        if not img_path.exists():
            ex["image"].convert("RGB").save(img_path)
        rows.append({
            "id": f"sqa-{ex.get('id', f'{i}')}",
            "image": str(img_path.resolve()),
            "question": question,
            "gold_answer": LETTERS[ans_idx],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="每个 split 最多保留多少条（调试用）")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    img_dir = root / "data" / "scienceqa" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    ds = load_dataset("derek-thomas/ScienceQA")

    for split, out_name in [("train", "benchmark_train.jsonl"), ("test", "eval_set.jsonl")]:
        rows = convert_split(ds[split], img_dir, args.limit)
        out = root / "data" / out_name
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[scienceqa] {split}: {len(rows)} 条带图样本 -> {out}")


if __name__ == "__main__":
    main()
