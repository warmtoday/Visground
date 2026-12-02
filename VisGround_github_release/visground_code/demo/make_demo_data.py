"""生成演示用的合成图像与题目（demo 用，无需任何真实数据集）。

生成 8 张 224x224 的简单图片：左蓝块(烧杯)、右绿块(量表)，
外加 1 张纯白图。同时写出演示输入 benchmark_train.jsonl 与 eval_set.jsonl。
"""
import json
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "images")
os.makedirs(IMG_DIR, exist_ok=True)


def make_image(path, draw_cat=False):
    img = Image.new("RGB", (224, 224), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([10, 60, 80, 180], fill=(60, 120, 220))   # beaker (blue)
    d.rectangle([140, 60, 210, 180], fill=(40, 170, 80))  # scale (green)
    if draw_cat:
        d.ellipse([90, 90, 130, 130], fill=(200, 120, 40))  # cat (orange) — 部分图故意不画
    img.save(path)


def main():
    train_rows, eval_rows = [], []
    for i in range(8):
        p = os.path.join(IMG_DIR, f"demo_{i}.png")
        has_cat = (i % 4 == 3)  # 25% 的图里有猫
        make_image(p, draw_cat=has_cat)
        present = ["beaker", "scale"] + (["cat"] if has_cat else [])
        row = {
            "id": f"demo-{i:04d}",
            "image": p,
            "question": "Is the reading on the right instrument above the middle mark?",
            "gold_answer": "yes" if i % 2 == 0 else "no",
            "present_entities": present,
        }
        (train_rows if i < 6 else eval_rows).append(row)

    for name, rows in [("benchmark_train.jsonl", train_rows), ("eval_set.jsonl", eval_rows)]:
        path = os.path.join(HERE, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[demo] wrote {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
