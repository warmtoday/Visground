"""阶段 1c：困难样本挖掘。

用未微调的学生模型对净化后的数据跑一轮推理，记录每个样本答案分布的
top-2 margin（最大两候选概率之差）；margin 越小样本越"难"，信息量越大。
按 margin 升序取前 top_k 条构成最终训练集。

mock 模式：用样本 id 哈希伪造 margin 值，验证选择逻辑。
"""
import argparse
import hashlib

from .data_gen import iter_jsonl, write_jsonl


def mock_margins(rows):
    """确定性伪 margin：由 id 哈希决定，保证可复现。"""
    out = {}
    for r in rows:
        h = int(hashlib.md5(r["id"].encode()).hexdigest()[:8], 16)
        out[r["id"]] = (h % 1000) / 1000.0
    return out


def real_margins(rows, student_model):
    """真实模式：学生模型推理，返回 {id: margin}。"""
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    try:  # transformers 新版改名
        from transformers import AutoModelForImageTextToText as _AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as _AutoVLM

    processor = AutoProcessor.from_pretrained(student_model)
    model = _AutoVLM.from_pretrained(student_model, torch_dtype=torch.bfloat16, device_map="cuda")
    margins = {}
    for r in rows:
        img = Image.open(r["image"]).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": r["question"] + "\nAnswer with a single letter."}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        top2 = torch.topk(torch.softmax(logits.float(), -1), 2).values
        margins[r["id"]] = float(top2[0] - top2[1])
    return margins


def select_hard(rows, margins, top_k):
    for r in rows:
        r["margin"] = margins[r["id"]]
    rows_sorted = sorted(rows, key=lambda r: r["margin"])
    return rows_sorted[: min(top_k, len(rows_sorted))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/filter.yaml")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    rows = list(iter_jsonl(args.input or cfg["filtered_jsonl"]))
    margins = mock_margins(rows) if args.mock else real_margins(rows, cfg["student_model"])
    selected = select_hard(rows, margins, cfg["hard_select_top_k"])
    write_jsonl(args.output or cfg["train_set_jsonl"], selected)
    ms = [r["margin"] for r in selected]
    print(f"[select] selected {len(selected)}/{len(rows)} samples, margin range [{min(ms):.3f}, {max(ms):.3f}]")


if __name__ == "__main__":
    main()
