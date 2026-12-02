"""教师模型的提示词模板与输出 JSON 格式定义。

教师被要求输出"带视觉证据引用的思维链"：每一步包含文字描述、
该步引用的视觉实体（名称 + 归一化坐标框）、以及该步结论。
强制第一步先观察图中关键实体（先观察后推理）。
"""

SYSTEM_PROMPT = (
    "You are a careful visual reasoning teacher. For each question about an image, "
    "produce a step-by-step chain of thought. EVERY step must explicitly cite the "
    "visual entities it relies on, with their approximate location in the image as a "
    "normalized bounding box [x1, y1, x2, y2] in [0, 1]. Step 1 MUST first describe "
    "the key entities you observe in the image before any inference. "
    "Never mention anything that is not visible in the image. "
    "Output STRICT JSON Lines only, with the schema given by the user."
)

USER_PROMPT_TEMPLATE = """Question: {question}

Answer the question with a visually-grounded chain of thought. Output STRICT JSON with this schema:

{{
  "rationale": [
    {{
      "step": 1,
      "text": "Observation/inference in natural language ...",
      "entities": [{{"name": "object name", "box": [x1, y1, x2, y2]}}],
      "conclusion": "conclusion of this step"
    }}
  ],
  "final_answer": "{final_answer_hint}"
}}

Rules:
1. step 1 must be pure observation of the image's key entities.
2. Every entity you mention MUST appear in "entities" with a bounding box.
3. Do not hallucinate: only cite things you actually see.
4. The final answer must follow from the rationale steps.
"""

# JSONL 样本格式（raw_rationales.jsonl 的一行）：
# {
#   "id": "scienceqa-0001",
#   "image": "path/to/image.png",
#   "question": "...",
#   "gold_answer": "B",
#   "teacher_answer": "B",
#   "rationale": [
#     {"step": 1, "text": "...", "entities": [{"name": "beaker", "box": [0.1, 0.2, 0.3, 0.5]}],
#      "conclusion": "..."}
#   ]
# }
