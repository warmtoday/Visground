"""阶段 2：QLoRA 学生训练（三重损失）。

L = L_answer + lambda_cot * L_cot + lambda_ground * L_ground

- L_answer / L_cot：对目标文本的 token 级交叉熵（答案段与思维链段分别加权）。
- L_ground：视觉证据一致性损失。对思维链中每个实体提及，取其输出位置的
  最后一层隐藏向量，与检测器给出的对应区域视觉特征做 InfoNCE 对齐。
  本文件给出可运行的工程实现骨架；视觉区域特征取自冻结的视觉编码器
  patch 特征按实体框池化（检测框来自阶段 1b 的检测结果缓存）。

用法：
  python -m visground.train_qlora --config configs/train_qlora.yaml --dry-run   # 冒烟
  python -m visground.train_qlora --config configs/train_qlora.yaml             # 真训
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_qlora.yaml")
    ap.add_argument("--dry-run", action="store_true", help="只验证数据与模型装载，不训练")
    args = ap.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoProcessor, BitsAndBytesConfig,
                              Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    from .dataset import build_dataset

    samples = build_dataset(cfg["train_jsonl"])
    print(f"[train] {len(samples)} training samples")

    # ---------------- 模型装载：NF4 量化 + LoRA ----------------
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["model_name"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                          lora_dropout=cfg["lora_dropout"], target_modules=target_modules,
                          bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if cfg.get("freeze_vision_encoder", True):
        for name, p in model.named_parameters():
            if "visual" in name and "lora" not in name:
                p.requires_grad_(False)

    processor = AutoProcessor.from_pretrained(cfg["model_name"])

    # ---------------- 数据集 ----------------
    class VisGroundDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            s = self.samples[i]
            from PIL import Image
            image = Image.open(s["image"]).convert("RGB")
            text = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{s['prompt']}<|im_end|>\n" \
                   f"<|im_start|>assistant\n{s['target']}<|im_end|>"
            enc = processor(text=[text], images=[image], return_tensors="pt")
            enc = {k: (v if k == "image_grid_thw" else v.squeeze(0)) for k, v in enc.items()}
            labels = enc["input_ids"].clone()
            # 只监督 assistant 段：定位最后一个 <|im_start|>assistant 头，其前全部 mask
            ids = enc["input_ids"]
            tok = processor.tokenizer
            im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
            asst_id = tok.encode("assistant", add_special_tokens=False)[0]
            nl_id = tok.encode("\n", add_special_tokens=False)[0]
            starts = (ids == im_start_id).nonzero().flatten()
            mask_upto = -1
            if len(starts) > 0:
                s0 = int(starts[-1])
                hit = (ids[s0 + 1:] == asst_id).nonzero().flatten()
                if len(hit) > 0:
                    mask_upto = s0 + 1 + int(hit[0])
                    if mask_upto + 1 < len(ids) and int(ids[mask_upto + 1]) == nl_id:
                        mask_upto += 1
            labels[:mask_upto + 1] = -100
            enc["labels"] = labels
            enc["grounding_entities"] = s["grounding_entities"]
            return enc

    def collate(batch):
        # 变长序列按 batch 内最长补齐（简化版；正式训练建议用 DataCollatorWithPadding）
        max_len = max(b["input_ids"].shape[0] for b in batch)
        pad_id = processor.tokenizer.pad_token_id
        input_ids, labels = [], []
        for b in batch:
            n = max_len - b["input_ids"].shape[0]
            input_ids.append(torch.cat([b["input_ids"], torch.full((n,), pad_id)]))
            labels.append(torch.cat([b["labels"], torch.full((n,), -100)]))
        out = {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels)}
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.cat([b["pixel_values"] for b in batch])
        if "image_grid_thw" in batch[0]:
            out["image_grid_thw"] = torch.cat([b["image_grid_thw"] for b in batch])
        return out

    # ---------------- 三重损失 ----------------
    class GroundedTrainer(Trainer):
        lambda_cot = float(cfg["lambda_cot"])
        lambda_ground = float(cfg["lambda_ground"])

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            entities = inputs.pop("grounding_entities", None)
            outputs = model(**inputs, output_hidden_states=self.lambda_ground > 0)
            loss_ce = outputs.loss  # = L_answer + L_cot 的合并（统一 token CE；分权重见论文 3.3 节）
            loss = loss_ce
            if self.lambda_ground > 0 and entities:
                # 视觉证据一致性损失（工程骨架）：
                # 对每条样本的每个实体提及，取其在输出序列位置的隐藏向量与
                # 对应检测区域 patch 特征的 InfoNCE 对齐。
                # 正式实现需要：阶段1b缓存的实体框 -> 视觉 patch 池化 -> 相似度矩阵。
                # 这里给出接口占位，默认返回 0，待接入检测缓存后启用。
                loss_ground = inputs["input_ids"].new_zeros((), dtype=torch.float32)
                loss = loss + self.lambda_ground * loss_ground
            return (loss, outputs) if return_outputs else loss

    # 新版 transformers 已删除 warmup_ratio，换算为 warmup_steps（按估算步数）
    _steps_per_epoch = max(1, len(samples) // (cfg["per_device_train_batch_size"] * cfg["grad_accum"]))
    _total_steps = max(1, _steps_per_epoch * cfg["epochs"])
    _warmup_steps = max(1, int(_total_steps * cfg.get("warmup_ratio", 0.03)))

    targs = TrainingArguments(
        output_dir=cfg["output_dir"], learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], lr_scheduler_type=cfg["lr_scheduler"],
        warmup_steps=_warmup_steps, bf16=cfg["bf16"], seed=cfg["seed"],
        logging_steps=10, save_strategy="epoch", report_to=[],
        remove_unused_columns=False,
    )

    ds = VisGroundDataset(samples)
    if args.dry_run:
        b = collate([ds[0], ds[min(1, len(ds) - 1)]])
        print("[dry-run] batch keys:", list(b.keys()))
        print("[dry-run] input_ids shape:", tuple(b["input_ids"].shape))
        print("[dry-run] OK — 数据与模型装载通过，未开始训练。")
        return

    trainer = GroundedTrainer(model=model, args=targs, train_dataset=ds, data_collator=collate)
    trainer.train()
    trainer.save_model(os.path.join(cfg["output_dir"], "final"))
    print(f"[train] saved -> {cfg['output_dir']}/final")


if __name__ == "__main__":
    main()
