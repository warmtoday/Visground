"""部署：AWQ INT4 量化 + 端侧延迟实测。

依赖 autoawq（pip install autoawq）。输出：
- 量化后模型目录
- 延迟/峰值显存/吞吐实测表（打印 JSON）
"""
import argparse
import json
import time


def quantize(model_dir, out_dir):
    from awq import AutoAWQForCausalLM  # 延迟导入
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoAWQForCausalLM.from_pretrained(model_dir)
    model.quantize(tok, quant_config={"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"})
    model.save_quantized(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[deploy] AWQ model saved -> {out_dir}")


def latency_test(model_dir, image_path, question, iters=20):
    import torch
    from transformers import AutoProcessor
    try:  # transformers 新版改名
        from transformers import AutoModelForImageTextToText as _AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as _AutoVLM

    processor = AutoProcessor.from_pretrained(model_dir)
    model = _AutoVLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")

    def one():
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=256)

    one()  # warmup
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        one()
    dt = (time.perf_counter() - t0) / iters
    result = {
        "avg_latency_s": round(dt, 4),
        "throughput_qps": round(1 / dt, 2),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_qlora.yaml")
    ap.add_argument("--model-dir", required=False, help="已合并 LoRA 的模型目录")
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--image", default=None)
    ap.add_argument("--question", default="What is in the image?")
    args = ap.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_dir = args.model_dir or cfg["output_dir"] + "/final_merged"
    if args.quantize:
        quantize(model_dir, model_dir + "_awq")
    if args.latency:
        latency_test(model_dir + "_awq", args.image, args.question)


if __name__ == "__main__":
    main()
