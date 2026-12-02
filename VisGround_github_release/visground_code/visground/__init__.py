"""VisGround: 视觉证据约束的轻量多模态推理蒸馏。

两阶段流水线:
  阶段1: data_gen (教师生成) -> evidence_filter (证据过滤) -> hard_select (困难样本挖掘)
  阶段2: train_qlora (QLoRA + 三重损失) -> evaluate -> deploy
"""

__version__ = "0.1.0"
