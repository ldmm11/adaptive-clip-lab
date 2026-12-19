"""CIFAR-100 zero-shot baseline for CLIP.

Usage:
    python scripts/run_zero_shot.py
    python scripts/run_zero_shot.py --batch-size 32
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Use the HuggingFace mirror by default (China network).
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import open_clip
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR100

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_linear_probe import CIFAR100Parquet, get_classes  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--classes-json", default="")
    parser.add_argument(
        "--parquet", default="data/cifar100/test.parquet", help="Local test parquet"
    )
    parser.add_argument("--out", default="experiments/results/zero_shot.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(args.model)
    model.eval()

    if Path(args.parquet).exists():
        dataset = CIFAR100Parquet(
            args.parquet, transform=preprocess, classes=get_classes(args)
        )
        print(f"Dataset: local parquet ({len(dataset)} images)")
    elif args.dataset == "cifar100":
        dataset = CIFAR100(
            root=args.data_root, train=False, download=True, transform=preprocess
        )
        print("Dataset: torchvision CIFAR-100 (downloaded)")
    else:
        raise FileNotFoundError(f"Missing parquet: {args.parquet}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    prompts = [f"a photo of a {name.replace('_', ' ')}." for name in dataset.classes]
    with torch.inference_mode():
        text = tokenizer(prompts).to(device)
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    top1_correct = 0
    top5_correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * image_features @ text_features.T
            top5 = logits.topk(5, dim=-1).indices.cpu()
            top1_correct += (top5[:, 0] == labels).sum().item()
            top5_correct += (top5 == labels[:, None]).any(dim=1).sum().item()
            total += labels.size(0)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start

    top1 = top1_correct / total
    top5 = top5_correct / total
    latency_ms = elapsed / total * 1000
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0
    )

    print(f"Top-1: {top1:.4f}")
    print(f"Top-5: {top5:.4f}")
    print(f"Latency: {latency_ms:.2f} ms/img (end-to-end, batch={args.batch_size})")
    print(f"Peak GPU memory: {peak_mem_mb:.0f} MB")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "pretrained": args.pretrained,
        "dataset": getattr(args, "dataset", "cifar100"),
        "batch_size": args.batch_size,
        "top1": f"{top1:.4f}",
        "top5": f"{top5:.4f}",
        "latency_ms": f"{latency_ms:.2f}",
        "peak_mem_mb": f"{peak_mem_mb:.0f}",
    }
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
