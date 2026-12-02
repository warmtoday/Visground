#!/usr/bin/env bash
# 完整真实流水线：在你的自有数据上跑 阶段1(构建数据) -> 阶段2(训练) -> 阶段3(评估)
# 使用前请准备:
#   data/benchmark_train.jsonl   训练集，每行: {"id","image","question","gold_answer"}
#   data/eval_set.jsonl          评测集，格式同上（image 为图片的绝对路径）
# 格式样例见 demo/benchmark_train.jsonl
# 用法: bash run_full_pipeline.sh
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p outputs

[ -f data/benchmark_train.jsonl ] || { echo "缺少 data/benchmark_train.jsonl，请先放入训练数据"; exit 1; }
[ -f data/eval_set.jsonl ]        || { echo "缺少 data/eval_set.jsonl，请先放入评测数据"; exit 1; }

echo "[1/5] 阶段1a：教师生成（Qwen3.8-27B-AWQ）..."
python -m visground.data_gen --config configs/teacher.yaml

echo "[2/5] 阶段1b：视觉证据过滤（OwlViT-v2）..."
python -m visground.evidence_filter --config configs/filter.yaml

echo "[3/5] 阶段1c：困难样本选择（学生 top-2 margin）..."
python -m visground.hard_select --config configs/filter.yaml

echo "[4/5] 阶段2：QLoRA 三重损失训练..."
TRAIN_CFG="${1:-configs/train_qlora.yaml}"   # mini 下载方案（3B 学生）请运行: bash run_full_pipeline.sh configs/train_qlora_3b.yaml
python -m visground.train_qlora --config "$TRAIN_CFG"

echo "[5/5] 阶段3：基准评估 ..."
python -m visground.evaluate --config configs/eval.yaml

echo ""
echo "=================================================="
echo " 全流程完成！"
echo "   - 评估报告: outputs/eval_report.json"
echo "   - 学生模型: outputs/visground_7b"
echo " 可选部署实测: python -m visground.deploy --config configs/train_qlora.yaml"
echo "=================================================="
