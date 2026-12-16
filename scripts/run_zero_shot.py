"""CIFAR-100 zero-shot baseline for CLIP.

Usage:
    python scripts/run_zero_shot.py
    python scripts/run_zero_shot.py --batch-size 32
"""

import argparse
import csv
import io
import os
import time
from datetime import datetime
from pathlib import Path

# Use the HuggingFace mirror by default (China network).
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100


class CIFAR100Parquet(Dataset):
    """CIFAR-100 from a local parquet file (fast in China).

    The parquet file has columns: img (dict with bytes/path), fine_label, coarse_label.
    """

    classes = [
        "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee",
        "beetle", "bicycle", "bottle", "bowl", "boy", "bridge", "bus",
        "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
        "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch",
        "crab", "crocodile", "cup", "dinosaur", "dolphin", "elephant",
        "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo",
        "keyboard", "lamp", "lawn_mower", "leopard", "lion", "lizard",
        "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
        "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree",
        "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy",
        "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
        "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper",
        "snail", "snake", "spider", "squirrel", "streetcar", "sunflower",
        "sweet_pepper", "table", "tank", "telephone", "television", "tiger",
        "tractor", "train", "trout", "tulip", "turtle", "wardrobe", "whale",
        "willow_tree", "wolf", "woman", "worm",
    ]

    def __init__(self, path, transform):
        self.df = pd.read_parquet(path, columns=["img", "fine_label"])
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["fine_label"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--parquet", default="data/cifar100/test.parquet", help="Local CIFAR-100 parquet"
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
        dataset = CIFAR100Parquet(args.parquet, transform=preprocess)
        print(f"Dataset: local parquet ({len(dataset)} images)")
    else:
        dataset = CIFAR100(
            root=args.data_root, train=False, download=True, transform=preprocess
        )
        print("Dataset: torchvision CIFAR-100 (downloaded)")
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
        "dataset": "cifar100",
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
