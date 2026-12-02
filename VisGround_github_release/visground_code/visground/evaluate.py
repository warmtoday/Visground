"""评估：在学生模型上跑基准评测并输出指标报告。

真实模式加载训练好的学生模型逐条推理；
mock 模式用规则答案跑通指标计算链路（验证 metrics.py 的报告逻辑）。
"""
import argparse
import json

from .data_gen import iter_jsonl
from .metrics import report


def mock_predict(rows):
    """规则答案：直接输出 gold 的一半正确、一半错误，制造可预期的指标。"""
    preds = []
    for i, r in enumerate(rows):
        pred = r["gold_answer"] if i % 2 == 0 else "Z"
        preds.append({
            "id": r["id"], "gold": r["gold_answer"], "pred": pred,
            "final_answer": pred,
            "rationale": [{"step": 1, "text": "observed.", "conclusion": pred}],
        })
    return preds


def real_predict(rows, model_path):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    try:  # transformers 新版改名
        from transformers import AutoModelForImageTextToText as _AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as _AutoVLM

    processor = AutoProcessor.from_pretrained(model_path)
    model = _AutoVLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cuda")
    preds = []
    for r in rows:
        img = Image.open(r["image"]).convert("RGB")
        q = r["question"].replace("Answer with a single letter.", "").strip()
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": q + "\nReason step by step, citing the visual evidence you observe, then give the final answer."}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512)
        gen = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        import re
        m = re.search(r"[Ff]inal answer\s*[:：]?\s*\(?([A-J])\b", gen)
        if m:
            m_letter = m.group(1)
        else:
            letters = re.findall(r"\b([A-J])\b", gen)
            m_letter = letters[-1] if letters else gen.strip()[-1:].upper()
        _rec = {"id": r["id"], "gold": r["gold_answer"], "pred": m_letter,
                "final_answer": m_letter,
                "rationale": [l for l in gen.splitlines() if l.strip()], "raw": gen}
        preds.append(_rec)
        with open("outputs/predictions.jsonl", "a") as _pf:
            _pf.write(json.dumps(_rec, ensure_ascii=False) + "\n")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--input", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    rows = list(iter_jsonl(args.input or cfg["eval_jsonl"]))
    preds = mock_predict(rows) if args.mock else real_predict(rows, cfg["model_path"])
    rep = report(preds)
    out = args.report or cfg["report_json"]
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print("[eval] report:", json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
