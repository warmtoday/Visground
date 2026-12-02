"""阶段 1a：教师生成。

真实模式（--backend vllm | transformers）调用强教师模型为每个样本生成
带视觉证据引用的结构化思维链；mock 模式（--mock）不加载任何模型，
写出一份内置的合成演示数据（故意混入幻觉步骤，供过滤器测试）。
"""
import argparse
import json
import random

from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- mock
def mock_generate(input_jsonl, output_jsonl):
    """生成一份合成演示数据：一半样本忠实，一半故意带幻觉步骤。"""
    rows = []
    for idx, s in enumerate(iter_jsonl(input_jsonl)):
        faithful = idx % 3 != 2  # 确定性：每 3 条混入 1 条幻觉样本
        # 演示图像里真实存在的实体由 demo 数据提供 (s["present_entities"])
        present = s.get("present_entities", ["beaker", "scale", "flask"])
        steps = [
            {
                "step": 1,
                "text": f"I observe a {present[0]} on the left and a {present[1]} on the right.",
                "entities": [
                    {"name": present[0], "box": [0.05, 0.3, 0.35, 0.8]},
                    {"name": present[1], "box": [0.6, 0.3, 0.9, 0.8]},
                ],
                "conclusion": "The image contains the apparatus needed for the measurement.",
            },
        ]
        if faithful:
            steps.append(
                {
                    "step": 2,
                    "text": f"The {present[1]} reading is above the middle mark.",
                    "entities": [{"name": present[1], "box": [0.6, 0.3, 0.9, 0.8]}],
                    "conclusion": "The measurement exceeds the reference value.",
                }
            )
        else:
            # 幻觉步骤：引用一个确定不在图中的实体
            ghost = "cat" if "cat" not in [p.lower() for p in present] else "piano"
            steps.append(
                {
                    "step": 2,
                    "text": f"There is also a {ghost} sitting on the bench next to the apparatus.",
                    "entities": [{"name": ghost, "box": [0.4, 0.4, 0.6, 0.7]}],
                    "conclusion": f"The {ghost} does not affect the measurement.",
                }
            )
        steps.append(
            {
                "step": len(steps) + 1,
                "text": "Combining the observations with the question.",
                "entities": [],
                "conclusion": s["gold_answer"],
            }
        )
        rows.append(
            {
                "id": s["id"],
                "image": s["image"],
                "question": s["question"],
                "gold_answer": s["gold_answer"],
                "teacher_answer": s["gold_answer"],
                "present_entities": present,
                "rationale": steps,
            }
        )
    write_jsonl(output_jsonl, rows)
    n_halluc = sum(
        1 for r in rows
        if any(e["name"] in ("cat", "piano") and e["name"] not in [p.lower() for p in r.get("present_entities", [])]
               for st in r["rationale"] for e in st["entities"])
    )
    print(f"[mock] wrote {len(rows)} synthetic rationales ({n_halluc} with hallucinated steps) -> {output_jsonl}")
    return rows


# ---------------------------------------------------------------- real
def real_generate(cfg):
    """vLLM 或 transformers 后端生成真实思维链。按需加载，避免 demo 环境报错。"""
    backend = cfg["backend"]
    if backend == "vllm":
        from PIL import Image
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams  # 延迟导入

        llm = LLM(model=cfg["teacher_model"], tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
                  max_model_len=8192, trust_remote_code=True,
                  gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.80)),
                  enforce_eager=bool(cfg.get("enforce_eager", False)))
        sp = SamplingParams(temperature=cfg["temperature"], max_tokens=cfg["max_new_tokens"])
        # 用模型自带的 chat template 构造提示（对 Qwen3-VL / Qwen2.5-VL 均兼容）
        processor = AutoProcessor.from_pretrained(cfg["teacher_model"], trust_remote_code=True)
        samples = list(iter_jsonl(cfg["input_jsonl"]))[: cfg["max_samples"]]
        inputs = []
        for s in samples:
            user_text = USER_PROMPT_TEMPLATE.format(
                question=s["question"], final_answer_hint="<answer letter or value>")
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image", "image": Image.open(s["image"]).convert("RGB")},
                    {"type": "text", "text": user_text},
                ]},
            ]
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs.append({"prompt": prompt,
                           "multi_modal_data": {"image": msgs[1]["content"][0]["image"]}})
        outs = llm.generate(inputs, sp)
        rows, failed = [], []
        for s, o in zip(samples, outs):
            text = o.outputs[0].text
            try:
                obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
                rationale = obj.get("rationale", [])
                ans = obj.get("final_answer", "")
            except Exception:
                failed.append({"id": s.get("id"), "raw_tail": text[-600:]})
                continue  # 解析失败丢弃并留档诊断
            rows.append({**s, "teacher_answer": ans, "rationale": rationale})
        write_jsonl(cfg["output_jsonl"], rows)
        if failed:
            write_jsonl("data/gen_failed.jsonl", failed[:50])
        print(f"[real] teacher generated {len(rows)} rationales (parse-failed {len(failed)}) -> {cfg['output_jsonl']}")
    else:
        raise NotImplementedError("transformers 后端作为备选，接口与 vLLM 一致；若 vLLM 不可用请自行补全或联系作者。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/teacher.yaml")
    ap.add_argument("--mock", action="store_true", help="不加载模型，生成合成演示数据")
    ap.add_argument("--input", default=None, help="覆盖输入 jsonl")
    ap.add_argument("--output", default=None, help="覆盖输出 jsonl")
    ap.add_argument("--backend", default=None, choices=["vllm", "transformers"])
    args = ap.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.backend:
        cfg["backend"] = args.backend
    inp = args.input or cfg["input_jsonl"]
    out = args.output or cfg["output_jsonl"]
    if args.mock:
        mock_generate(inp, out)
    else:
        cfg["input_jsonl"], cfg["output_jsonl"] = inp, out
        real_generate(cfg)


if __name__ == "__main__":
    main()
