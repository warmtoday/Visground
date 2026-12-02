# VisGround

**VisGround: Visually-Grounded Reasoning Distillation for Lightweight Multimodal Large Language Models via Parameter-Efficient Fine-Tuning**

对应 Informatics 特刊投稿论文一的全套实验代码。两阶段流水线：

- **阶段 1（数据构建）**：教师模型生成带视觉证据引用的思维链 → 视觉证据过滤器剔除幻觉步骤 → 困难样本挖掘；
- **阶段 2（学生训练）**：QLoRA 微调 + 三重损失（答案损失 + CoT 蒸馏损失 + 视觉证据一致性损失）。

---

## 1. 环境要求

**硬件**：Linux（Ubuntu 22.04/24.04 推荐）+ 2 × NVIDIA RTX 5090（各 32GB）。

**重要**：RTX 5090 是 Blackwell 架构（sm_120），需要 **NVIDIA 驱动 ≥ 570、CUDA 12.8+、PyTorch 2.7+（cu128 及以上构建）**。本仓库默认 Linux 原生环境，无需 WSL2。

### 1.1 一键安装

```bash
# 先确认驱动（应显示 2 张 RTX 5090，CUDA Version >= 12.8）
nvidia-smi

# 一键安装（驱动自检 + 虚拟环境 + PyTorch cu128 + 全部依赖）
bash setup_linux.sh
```

安装完成后按顺序执行（详见随包《安装教程》）：

```bash
bash demo/run_demo.sh        # ① 零依赖 mock demo（约 2 分钟）
bash download_models.sh      # ② 下载模型（默认 standard ~41GB，已启用国内镜像；
                             #    可选 mini ~26GB / full ~60GB，见脚本头部说明）
bash run_mini_real.sh        # ③ 真实模型 + GPU 迷你冒烟（8 张图全流程）
bash run_full_pipeline.sh    # ④ 自有数据完整实验（先放入 data/*.jsonl）
```

### 1.2 快速验证环境

```bash
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# 期望输出类似: 2.8.0+cu128 True 2
```

---

## 2. 零依赖测试 Demo（先跑通这个！）

demo 不需要 GPU、不需要下载任何模型，几分钟内跑通整条流水线（mock 教师数据 + 模拟检测器 + 模拟训练校验），用于确认代码结构无误：

```bash
pip install -r requirements-demo.txt   # 仅 numpy / pillow / pyyaml
bash demo/run_demo.sh
```

预期输出：`[DEMO] ALL STEPS PASSED`，并在 `demo/output/` 下生成：
- `raw_rationales.jsonl`（模拟教师生成的带证据引用的思维链，故意混入幻觉步骤）
- `filtered_rationales.jsonl`（过滤后的净化数据）
- `train_set.jsonl`（困难样本选择后的最终训练集）
- `eval_report.json`（mock 评估指标）

---

## 3. 完整实验流水线（真实模式）

### 阶段 1a：教师生成（需要 GPU）

```bash
# 需要 vLLM + 一张可放下 AWQ INT4 版 32B 的显卡（约 20GB）
python -m visground.data_gen --config configs/teacher.yaml
```

输出 `data/raw_rationales.jsonl`。教师模型默认 **`ulkaa/Qwen3.8-27B-AWQ-INT4`**（2026-08 发布的 Qwen3.8-27B 社区 AWQ INT4 版：语言侧 W4A16、视觉塔保留 BF16，约 18GB 显存，**单张 5090 即可推理**；Qwen3.8-27B 是稠密 27B 原生视觉-语言模型，262K 上下文，官方强项即视觉 grounding）。要求 `transformers>=5.8` 与较新版 vLLM（Qwen3.8 是新架构 `qwen3_5`，若报"无法识别架构"直接 `pip install -U transformers vllm` 到最新）。备选：`cyankiwi/Qwen3.8-27B-AWQ-INT4`（含 MTP 推测解码），或官方 bf16 原版 `Qwen/Qwen3.8-27B`（约 56GB，需把 `tensor_parallel_size` 改为 2 双卡运行）。

### 阶段 1b：视觉证据过滤

```bash
python -m visground.evidence_filter --config configs/filter.yaml
```

检测器默认用 **OwlViT-v2**（transformers 原生支持，零编译）；如需换 Grounding DINO，见 `visground/evidence_filter.py` 顶部注释。阈值 τ（单步证据得分）、ρ（整链通过率）在 `configs/filter.yaml` 中调节。

### 阶段 1c：困难样本选择

```bash
python -m visground.hard_select --config configs/filter.yaml
```

按学生模型 top-2 margin 升序选取前 `--top-k` 条。

### 阶段 2a：QLoRA 训练

```bash
python -m visground.train_qlora --config configs/train_qlora.yaml
```

默认配置：Qwen2.5-VL-7B、NF4 + LoRA(r=16, α=32)、三重损失。3B 只需把 `model_name` 改为 `Qwen/Qwen2.5-VL-3B-Instruct`。先用 `--dry-run` 做数据冒烟检查。

### 阶段 2b：评估与部署

```bash
python -m visground.evaluate --config configs/eval.yaml        # 主基准评估
python -m visground.deploy --config configs/train_qlora.yaml   # AWQ 量化 + 延迟实测
```

---

## 4. 目录结构

```
visground/
├── README.md
├── requirements.txt          # 完整环境（Linux 原生）
├── requirements-demo.txt     # demo 专用（极简）
├── setup_linux.sh            # Linux 一键环境脚本
├── configs/                  # 全部实验配置
├── visground/                # 核心代码包
│   ├── prompts.py            # 教师提示词与 JSON 格式定义
│   ├── data_gen.py           # 阶段 1a：教师生成（含 --mock）
│   ├── evidence_filter.py    # 阶段 1b：视觉证据过滤（含 --mock）
│   ├── hard_select.py        # 阶段 1c：困难样本挖掘
│   ├── dataset.py            # 训练数据集构造
│   ├── train_qlora.py        # 阶段 2：QLoRA 三重损失训练
│   ├── metrics.py            # 忠实性指标（不一致率、证据支撑度）
│   ├── evaluate.py           # 基准评估（含 --mock）
│   └── deploy.py             # AWQ 量化与端侧延迟测试
├── demo/
│   ├── run_demo.sh           # 一键 demo
│   └── make_demo_data.py     # 生成合成演示图像与题目
└── tests/test_pipeline.py    # 单元测试
```

## 5. 常见问题

- **bitsandbytes 报 CUDA 错误**：确认 `torch.version.cuda` 为 12.8；`pip install -U bitsandbytes`。
- **vLLM 装不上 / 教师加载报错**：Qwen3.8-27B 是新架构（`qwen3_5`），需要 `transformers>=5.8` 和较新版 vLLM；先 `pip install -U transformers vllm` 再试。若仍失败，教师生成改用 transformers 后端：`python -m visground.data_gen --backend transformers`。
- **多卡并行**：两张 5090 可同时跑两个随机种子（用 `CUDA_VISIBLE_DEVICES=0/1` 分别启动）；教师 Qwen3.8-27B AWQ 版单卡即可，无需张量并行。
- **显存不够**：7B QLoRA 单卡约需 24GB，5090(32GB) 够用；若把批大小调小，可把 `per_device_train_batch_size` 降到 4、梯度累积升到 16。
