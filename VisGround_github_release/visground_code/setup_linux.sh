#!/usr/bin/env bash
# VisGround Linux 一键环境安装（Ubuntu 22.04/24.04 + 2x RTX 5090，有网络）
# 用法: bash setup_linux.sh
set -e
cd "$(dirname "$0")"

echo "[1/6] 检查 NVIDIA 驱动与 GPU ..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "未检测到 NVIDIA 驱动，尝试自动安装（Ubuntu 官方源）..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq ubuntu-drivers-common
  sudo ubuntu-drivers install
  echo "驱动安装完成。请重启服务器后重新运行本脚本。"
  exit 0
fi
nvidia-smi

echo "[2/6] 安装系统依赖 ..."
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-dev git curl build-essential

PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
echo "[3/6] 使用 $($PY --version 2>&1) 创建虚拟环境 .venv ..."
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

echo "[4/6] 安装 PyTorch (cu128 构建, 支持 RTX 5090 / Blackwell sm_120) ..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "[5/6] 安装其余依赖 ..."
pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"

echo "[6/6] 验证 GPU ..."
python - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| available:", torch.cuda.is_available(), "| gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print("  GPU", i, torch.cuda.get_device_name(i))
assert torch.cuda.is_available(), "CUDA 不可用：请检查驱动版本（RTX 5090 需 >= 570）"
EOF

echo ""
echo "=================================================="
echo " 安装完成！先激活虚拟环境，再按顺序执行："
echo "   source .venv/bin/activate   # 每个新终端窗口都要先执行这句"
echo "   1) bash demo/run_demo.sh        # 零依赖 mock demo（2 分钟）"
echo "   2) bash download_models.sh      # 下载模型（mini ~26GB / standard ~41GB / full ~60GB）"
echo "   3) bash run_mini_real.sh        # 真实模型 + GPU 冒烟"
echo "=================================================="
