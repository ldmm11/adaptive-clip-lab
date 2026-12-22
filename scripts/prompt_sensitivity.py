"""零样本基线的提示词敏感性检查（三个数据集，只用缓存的冻结特征）。

动机：论文所有 zero-shot 数字都用单一模板 `a photo of a {class}.`。DTD 的类名是
形容词（banded / striped / …），该模板语法上并不自然，零样本可能被低估。
本脚本在同一份测试特征上换几组模板重算 zero-shot Top-1，回答两个问题：
1. 换模板后 zero-shot 会升多少；
2. 「16 张图 vs 类名」的诊断量（NCM − zero-shot）是否仍然成立。

模板分两类：
- generic：跨数据集通用的 CLIP 模板；
- specific：针对数据集语法的模板（DTD 的 texture 后缀、Flowers 的 flower 后缀）。

用法：
    python scripts/prompt_sensitivity.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import get_classes  # noqa: E402

DATASETS = [
    ("cifar100", "data/cifar100", ""),
    ("flowers102", "data/flowers102", "data/flowers102/classes.json"),
    ("dtd", "data/dtd", "data/dtd/classes.json"),
]

GENERIC = [
    "a photo of a {c}.",
    "a photo of the {c}.",
    "a close-up photo of a {c}.",
    "a good photo of a {c}.",
    "a blurry photo of a {c}.",
    "a photo of a small {c}.",
    "a photo of a large {c}.",
]

SPECIFIC = {
    "dtd": ["a {c} texture.", "a photo of a {c} texture."],
    "flowers102": ["a photo of a {c}, a type of flower."],
    "cifar100": [],
}


def encode_text(model, tokenizer, prompts, device):
    with torch.no_grad():
        feats = model.encode_text(tokenizer(prompts).to(device)).cpu()
    return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def top1(feats, labels, text_feats):
    logits = 100.0 * feats @ text_feats.t()
    return (logits.argmax(1) == labels).float().mean().item() * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--out", default="experiments/results/prompt_sensitivity.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(
        args.model, pretrained=str(ROOT / args.pretrained), device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    rows = []
    for dataset, data_root, classes_json in DATASETS:
        ds_args = argparse.Namespace(
            classes_json=str(ROOT / classes_json) if classes_json else ""
        )
        classes = [c.replace("_", " ") for c in get_classes(ds_args)]
        cache = ROOT / f"experiments/features/{dataset}_test_{args.model}.pt"
        obj = torch.load(cache, map_location="cpu")
        feats, labels = obj["feats"], obj["labels"]

        templates = GENERIC + SPECIFIC.get(dataset, [])
        per_template = []
        for t in templates:
            tf = encode_text(model, tokenizer, [t.format(c=c) for c in classes], device)
            per_template.append(top1(feats, labels, tf))
            kind = "specific" if t in SPECIFIC.get(dataset, []) else "generic"
            rows.append(
                {
                    "dataset": dataset,
                    "template": t,
                    "kind": kind,
                    "zero_shot_top1": round(per_template[-1], 2),
                }
            )

        # generic 模板集成（文本原型取平均后重新归一化）
        gen_feats = []
        for t in GENERIC:
            gen_feats.append(
                encode_text(model, tokenizer, [t.format(c=c) for c in classes], device)
            )
        ens = torch.stack(gen_feats).mean(dim=0)
        ens = ens / ens.norm(dim=-1, keepdim=True)
        ens_top1 = top1(feats, labels, ens)
        rows.append(
            {
                "dataset": dataset,
                "template": "ENSEMBLE(generic, mean)",
                "kind": "ensemble",
                "zero_shot_top1": round(ens_top1, 2),
            }
        )
        print(
            f"{dataset}: single-template range {min(per_template):.2f}-"
            f"{max(per_template):.2f}, generic ensemble {ens_top1:.2f}"
        )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
