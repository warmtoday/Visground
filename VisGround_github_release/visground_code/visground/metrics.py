"""忠实性指标。

- inconsistency_rate: 思维链结论与最终答案互相矛盾的样本比例。
  简化实现：最后一条 rationale 的 conclusion 与 final_answer 不一致即计 1。
- grounding_support: 步骤级证据支撑度（0-1），来自阶段 1b 的 step_scores。
- 报告同时输出均值与标准差（主实验跨 3 种子调用后在外层聚合）。
"""
import json
import statistics


import re

def _letter(s):
    m = re.search(r"answer is\s*\(?([A-J])\b", s) or \
        re.search(r"[Ff]inal answer\s*[:\u003a]?\s*\(?([A-J])\b", s)
    if m:
        return m.group(1)
    s = s.strip()
    return s.strip("().").upper()[:1] if re.fullmatch(r"\(?[A-J]\)?\.?", s) else None


def inconsistency_rate(predictions):
    """rationale 为字符串行列表；结论句字母 vs final_answer 字母。"""
    bad = counted = 0
    for p in predictions:
        final = _letter(str(p.get("final_answer", "")))
        concl = None
        for ln in reversed(p.get("rationale") or []):
            ln = ln if isinstance(ln, str) else str(ln.get("conclusion", ""))
            if "answer is" in ln:   # 只认结论句，排除 Final answer 行自身
                concl = _letter(ln)
                break
        if concl and final:
            counted += 1
            if concl != final:
                bad += 1
    return bad / max(1, counted)


def grounding_support(samples_with_evidence):
    """samples 中带 evidence.step_scores 的，返回全步骤平均得分。"""
    scores = []
    for s in samples_with_evidence:
        ev = s.get("evidence")
        if ev and ev.get("step_scores"):
            scores.extend(ev["step_scores"])
    if not scores:
        return None
    return statistics.mean(scores), statistics.stdev(scores) if len(scores) > 1 else 0.0


def accuracy(predictions):
    n = sum(1 for p in predictions if str(p.get("pred", "")).strip() == str(p.get("gold", "")).strip())
    return n / max(1, len(predictions))


def report(predictions, samples_with_evidence=None):
    r = {
        "n": len(predictions),
        "accuracy": accuracy(predictions),
        "inconsistency_rate": inconsistency_rate(predictions),
    }
    if samples_with_evidence is not None:
        gs = grounding_support(samples_with_evidence)
        if gs:
            r["grounding_support_mean"], r["grounding_support_std"] = gs
    return r


if __name__ == "__main__":
    import sys

    preds = json.load(open(sys.argv[1]))
    ev = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    print(json.dumps(report(preds, ev), indent=2))
