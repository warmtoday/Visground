"""训练数据集构造：把过滤后的思维链转成 (图像, prompt, target) 训练样本。

target 是教师的结构化思维链（序列化文本），训练时学生学"模仿这个过程"。
grounding_targets 记录思维链中出现的实体名 -> 供视觉证据一致性损失使用。
"""
from .data_gen import iter_jsonl


def rationale_to_text(rationale):
    lines = []
    for st in rationale:
        ents = ", ".join(e["name"] for e in st.get("entities", []))
        tag = f" [sees: {ents}]" if ents else ""
        lines.append(f"Step {st['step']}: {st['text']}{tag} => {st['conclusion']}")
    return "\n".join(lines)


def build_sample(r):
    q = r["question"].replace("Answer with a single letter.", "").strip()
    prompt = q + "\nReason step by step, citing the visual evidence you observe, then give the final answer."
    target = rationale_to_text(r["rationale"]) + f"\nFinal answer: {r['teacher_answer']}"
    grounding_entities = sorted({e["name"] for st in r["rationale"] for e in st.get("entities", [])})
    return {
        "id": r["id"],
        "image": r["image"],
        "prompt": prompt,
        "target": target,
        "grounding_entities": grounding_entities,
    }


def build_dataset(jsonl_path):
    return [build_sample(r) for r in iter_jsonl(jsonl_path)]
