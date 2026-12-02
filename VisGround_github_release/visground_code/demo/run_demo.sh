#!/usr/bin/env bash
# VisGround 零依赖测试 demo：跑通 阶段1(生成->过滤->选择) -> 阶段2(mock评估)
# 不需要 GPU，不需要下载模型。期望结尾输出 [DEMO] ALL STEPS PASSED。
set -e
cd "$(dirname "$0")/.."

# 自动激活虚拟环境（setup_linux.sh 创建的 .venv），没有再退回系统 python3
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi
PY=$(command -v python || command -v python3)
echo "使用解释器: $PY"

OUT=demo/output
mkdir -p "$OUT"

echo "==[1/5] 生成演示图像与题目 =="
$PY demo/make_demo_data.py

echo "==[2/5] 阶段1a：mock 教师生成（故意混入幻觉步骤）=="
$PY -m visground.data_gen --mock \
  --input demo/benchmark_train.jsonl \
  --output "$OUT/raw_rationales.jsonl"

echo "==[3/5] 阶段1b：视觉证据过滤（mock 检测器）=="
$PY -m visground.evidence_filter --mock \
  --input "$OUT/raw_rationales.jsonl" \
  --output "$OUT/filtered_rationales.jsonl"

echo "==[4/5] 阶段1c：困难样本选择（mock margin）=="
$PY -m visground.hard_select --mock \
  --input "$OUT/filtered_rationales.jsonl" \
  --output "$OUT/train_set.jsonl"

echo "==[5/5] 阶段2：mock 评估（指标链路验证）=="
$PY -m visground.evaluate --mock \
  --input demo/eval_set.jsonl \
  --report "$OUT/eval_report.json"

echo "== 单元测试 =="
$PY tests/test_pipeline.py

echo ""
echo "[DEMO] ALL STEPS PASSED"
echo "产物目录: $OUT"
ls -la "$OUT"
