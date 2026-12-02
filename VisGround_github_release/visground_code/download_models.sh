#!/usr/bin/env bash
# 一键下载 VisGround 模型权重（默认启用国内镜像 hf-mirror.com）
# 用法:
#   bash download_models.sh           # 默认 standard 方案
#   bash download_models.sh mini      # 最小方案 ~26GB（3B 学生全流程，无自动评估）
#   bash download_models.sh standard  # 精简方案 ~41GB（7B 学生全流程，无自动评估）
#   bash download_models.sh full      # 完整方案 ~60GB（含 19GB 评估裁判，复现论文全部表格）
# 旧用法 bash download_models.sh --skip-judge 等同 standard
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

# ---- 国内镜像（默认启用）----
# 若你的服务器可直连 huggingface.co 且速度更快，把下一行删掉或注释掉即可
export HF_ENDPOINT=https://hf-mirror.com
# 国内必须关闭 Xet 通道：Xet 的 CDN（us.aws.cdn.hf.co）国内不通，
# 不关闭会报 "CAS Client Error / File reconstruction error"
export HF_HUB_DISABLE_XET=1
echo "模型源: $HF_ENDPOINT (Xet 已关闭)"

SCHEME="${1:-standard}"
[ "$SCHEME" = "--skip-judge" ] && SCHEME=standard

dl () {
  echo ""
  echo "==================== 下载 $1 ===================="
  hf download "$1"
}

# ---- 三个方案共用的核心模型（任何方案都要下）----
dl ulkaa/Qwen3.8-27B-AWQ-INT4            # 教师（阶段1a）约 18GB，已是 INT4 最小形态
dl google/owlv2-base-patch16-ensemble    # 开放词汇检测器（阶段1b）约 0.6GB
dl Qwen/Qwen2.5-VL-3B-Instruct           # 困难样本打分学生（阶段1c）约 7.5GB
                                         # 兼作 mini 方案的学生训练本体

case "$SCHEME" in
  mini)
    echo ""
    echo ">>> mini 方案：3B 学生全流程，共约 26GB"
    echo ">>> 训练时请使用 3B 配置: python -m visground.train_qlora --config configs/train_qlora_3b.yaml"
    ;;
  standard)
    dl Qwen/Qwen2.5-VL-7B-Instruct       # 7B 学生训练本体（阶段2）约 15GB
    echo ""
    echo ">>> standard 方案：7B 学生全流程（评估靠人工抽检），共约 41GB"
    ;;
  full)
    dl Qwen/Qwen2.5-VL-7B-Instruct       # 7B 学生训练本体（阶段2）约 15GB
    dl Qwen/Qwen2.5-VL-32B-Instruct-AWQ  # MLLM 评估裁判（阶段3）约 19GB
    echo ""
    echo ">>> full 方案：复现论文全部表格，共约 60GB"
    ;;
  *)
    echo "未知方案: $SCHEME（可选: mini / standard / full）"; exit 1
    ;;
esac

echo ""
echo "下载完成。模型缓存目录: ${HF_HOME:-~/.cache/huggingface}"
echo "下一步: bash run_mini_real.sh"
