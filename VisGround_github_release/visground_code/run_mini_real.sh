#!/usr/bin/env bash
# 真实模型 + GPU 迷你冒烟：在 8 张 demo 图上跑真实管线（验证环境、显卡、模型全部就绪）
# 前置条件: 已运行 setup_linux.sh 和 download_models.sh
# 用法: bash run_mini_real.sh
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p data outputs

echo "[0/5] 重新生成 demo 数据（自动修正图像路径）..."
python demo/make_demo_data.py

echo "[1/5] 阶段1a：教师生成（真实 Qwen3.8-27B-AWQ，单卡 GPU）..."
if [ -s data/raw_rationales.jsonl ]; then
  echo "      检测到 data/raw_rationales.jsonl 已存在，跳过教师生成（删除此文件可强制重跑）。"
else
  python -m visground.data_gen --config configs/teacher.yaml \
    --input demo/benchmark_train.jsonl --output data/raw_rationales.jsonl
fi

echo "[2/5] 阶段1b：视觉证据过滤（真实 OwlViT-v2 检测器）..."
python -m visground.evidence_filter --config configs/filter.yaml

echo "[3/5] 阶段1c：困难样本选择（真实 Qwen2.5-VL-3B 打分）..."
python -m visground.hard_select --config configs/filter.yaml

echo "[4/5] 阶段2：QLoRA 训练 dry-run（验证数据与模型装载，不真训练）..."
TRAIN_CFG="${1:-configs/train_qlora.yaml}"   # mini 下载方案用户请运行: bash run_mini_real.sh configs/train_qlora_3b.yaml
python -m visground.train_qlora --config "$TRAIN_CFG" --dry-run

echo "[5/5] 评估链路（mock 指标验证）..."
python -m visground.evaluate --mock --input demo/eval_set.jsonl --report outputs/eval_report.json

echo ""
echo "=================================================="
echo " MINI REAL RUN 全部通过！环境与模型均正常。"
echo " 接下来：把自己的数据放进 data/ 后运行 bash run_full_pipeline.sh"
echo "（8 条样本的迷你真训练可跑: python -m visground.train_qlora --config configs/train_qlora.yaml）"
echo "=================================================="
