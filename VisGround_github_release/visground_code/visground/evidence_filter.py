"""阶段 1b：视觉证据过滤器。

对每条教师思维链的每一步，抽取其引用的实体，用零样本检测器在图上检测，
计算单步证据得分 s_t = （成功检测到的实体数）/（引用实体总数），
s_t >= tau 则该步通过；整链通过比例 >= rho 才保留整条样本。

检测器默认 OwlViT-v2（transformers 原生，零编译）。
如需 Grounding DINO：pip install groundingdino-py 后用其 predict 接口替换
Detector.detect()，返回格式约定为 [(box_xyxy_01, score), ...]。
"""
import argparse
import json

from .data_gen import iter_jsonl, write_jsonl


class FakeDetector:
    """mock 检测器：只认样本 present_entities 白名单里的实体。"""

    def __init__(self, **_):
        pass

    def detect(self, image_path, entity_names, present_entities):
        found = []
        for name in entity_names:
            if name.lower() in [p.lower() for p in present_entities]:
                found.append({"name": name, "box": [0.1, 0.1, 0.3, 0.3], "score": 0.9})
        return found


class OwlViTDetector:
    """真实检测器：google/owlv2-base-patch16-ensemble，零样本目标检测。"""

    def __init__(self, model_name="google/owlv2-base-patch16-ensemble", score_thresh=0.15, device="cuda"):
        from transformers import pipeline

        self.pipe = pipeline("zero-shot-object-detection", model=model_name, device=device)
        self.score_thresh = score_thresh

    def detect(self, image_path, entity_names, present_entities=None):
        if not entity_names:
            return []
        from PIL import Image
        import re

        # OwlViT 文本编码器有 16 token 上限：去掉括号注释、截断，避免超长
        def _clean(n):
            n = re.sub(r"\s*\(.*?\)\s*", " ", str(n)).strip()
            return n[:48] if len(n) > 48 else n

        labels = sorted({_clean(n) for n in entity_names if _clean(n)})
        if not labels:
            return []
        with Image.open(image_path) as im:
            w, h = im.size
        out = self.pipe(image_path, candidate_labels=labels)
        found = [
            {"name": o["label"], "box": [o["box"]["xmin"] / w, o["box"]["ymin"] / h,
                                         o["box"]["xmax"] / w, o["box"]["ymax"] / h],
             "score": o["score"]}
            for o in out if o["score"] >= self.score_thresh
        ]
        return found


def step_evidence_score(step, detected_names):
    import re

    def _clean(n):
        n = re.sub(r"\s*\(.*?\)\s*", " ", str(n)).strip()
        return n[:48] if len(n) > 48 else n

    ents = [_clean(e["name"]).lower() for e in step.get("entities", [])]
    if not ents:
        return 1.0  # 无实体引用的步（如纯结论步）视为中性通过
    hit = sum(1 for e in ents if e in detected_names)
    return hit / len(ents)


def filter_rationales(rows, detector, tau, rho, score_key=None):
    kept, dropped = [], []
    for r in rows:
        entities = [e["name"] for st in r["rationale"] for e in st.get("entities", [])]
        det = detector.detect(r["image"], entities, present_entities=r.get("present_entities", []))
        detected = {d["name"].lower() for d in det}
        if not r.get("rationale"):
            d = dict(r)
            d["evidence"] = {"step_scores": [], "pass_ratio": 0.0}
            dropped.append(d)
            continue
        scores = [step_evidence_score(st, detected) for st in r["rationale"]]
        pass_ratio = sum(1 for s in scores if s >= tau) / len(scores)
        r = dict(r)
        r["evidence"] = {"step_scores": scores, "pass_ratio": pass_ratio}
        (kept if pass_ratio >= rho else dropped).append(r)
    return kept, dropped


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
    inp = args.input or cfg["input_jsonl"]
    out = args.output or cfg["filtered_jsonl"]
    rows = list(iter_jsonl(inp))
    if args.mock:
        detector = FakeDetector()
    else:
        detector = OwlViTDetector(cfg["detector_model"], cfg.get("detector_score_thresh", 0.15))
    kept, dropped = filter_rationales(rows, detector, cfg["tau"], cfg["rho"])
    write_jsonl(out, kept)
    print(f"[filter] kept {len(kept)}/{len(rows)} (dropped {len(dropped)}) -> {out}")
    if dropped:
        print(f"[filter] e.g. dropped id={dropped[0]['id']} pass_ratio={dropped[0]['evidence']['pass_ratio']:.2f}")


if __name__ == "__main__":
    main()
