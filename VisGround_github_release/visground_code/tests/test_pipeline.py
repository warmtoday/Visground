"""流水线单元测试：验证 mock 模式的各环节行为符合预期。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visground.data_gen import iter_jsonl
from visground.evidence_filter import FakeDetector, filter_rationales, step_evidence_score
from visground.hard_select import mock_margins, select_hard
from visground.metrics import accuracy, inconsistency_rate, report

OUT = "demo/output"


def t(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}")
    if not cond:
        raise AssertionError(name)


def main():
    raw = list(iter_jsonl(f"{OUT}/raw_rationales.jsonl"))
    filt = list(iter_jsonl(f"{OUT}/filtered_rationales.jsonl"))
    train = list(iter_jsonl(f"{OUT}/train_set.jsonl"))

    t("raw 数据非空", len(raw) > 0)
    t("过滤后数量减少（幻觉样本被剔除）", len(filt) < len(raw))
    t("过滤产物带 evidence 字段", all("evidence" in r for r in filt))
    t("保留样本 pass_ratio >= rho=0.9", all(r["evidence"]["pass_ratio"] >= 0.9 for r in filt))
    t("困难样本选择输出非空且 <= 输入", 0 < len(train) <= len(filt))
    t("选择结果带 margin 字段", all("margin" in r for r in train))

    # step 得分函数
    s1 = step_evidence_score({"entities": [{"name": "beaker"}]}, {"beaker"})
    s2 = step_evidence_score({"entities": [{"name": "cat"}]}, {"beaker"})
    s3 = step_evidence_score({"entities": []}, set())
    t("实体命中得 1.0", s1 == 1.0)
    t("实体未命中得 0.0", s2 == 0.0)
    t("无实体步中性通过", s3 == 1.0)

    # 过滤器行为：含猫(幻觉)的样本应被丢弃（猫只在 25% 图中）
    det = FakeDetector()
    kept, dropped = filter_rationales(raw, det, tau=0.8, rho=0.9)
    hallucinated = [
        r for r in raw
        if any(e["name"].lower() not in [p.lower() for p in r.get("present_entities", [])]
               for st in r["rationale"] for e in st["entities"])
    ]
    t("存在故意混入的幻觉样本", len(hallucinated) > 0)
    t("所有幻觉样本都被丢弃", all(r["id"] in {d["id"] for d in dropped} for r in hallucinated))

    # 指标链路
    rep = json.load(open(f"{OUT}/eval_report.json"))
    t("评估报告含 accuracy", 0.0 <= rep["accuracy"] <= 1.0)
    t("评估报告含 inconsistency_rate", 0.0 <= rep["inconsistency_rate"] <= 1.0)
    t("mock 评估 accuracy 应为 0.5（一半对一半错）", abs(rep["accuracy"] - 0.5) < 1e-9)

    print("ALL UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
