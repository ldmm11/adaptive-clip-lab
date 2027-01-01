"""Linear probe on frozen CLIP features for CIFAR-100.

Usage:
    python scripts/run_linear_probe.py --shots 0      # full training set
    python scripts/run_linear_probe.py --shots 16     # 16-shot per class, 3 seeds
"""

import argparse
import csv
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

CLASSES = [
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


class CIFAR100Parquet(Dataset):
    classes = CLASSES

    def __init__(self, path, transform, classes=None):
        self.df = pd.read_parquet(path, columns=["img", "fine_label"])
        self.transform = transform
        self.classes = classes or CLASSES

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["fine_label"])


def get_classes(args):
    """从 --classes-json 读取类名；没有则回退 CIFAR-100。"""
    classes_json = getattr(args, "classes_json", "")
    if classes_json and Path(classes_json).exists():
        return json.loads(Path(classes_json).read_text(encoding="utf-8"))
    return CLASSES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--data-root", default="data/cifar100")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--classes-json", default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shots", type=int, default=0, help="0 = full training set")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--out", default="experiments/results/linear_probe.csv")
    return parser.parse_args()


def extract_features(model, loader, device):
    feats, labels = [], []
    start = time.time()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            z = model.encode_image(images)
            z = z / z.norm(dim=-1, keepdim=True)
            feats.append(z.cpu())
            labels.append(targets)
    elapsed = time.time() - start
    return torch.cat(feats), torch.cat(labels), elapsed


def get_features(args, split, model, preprocess, device):
    dataset_name = getattr(args, "dataset", "cifar100")
    cache = Path("experiments/features") / f"{dataset_name}_{split}_{args.model}.pt"
    if cache.exists():
        obj = torch.load(cache, map_location="cpu")
        # 缓存按 --dataset 命名；若只改 --data-root 不改 --dataset，会静默复用别的数据集的特征
        cached_root = obj.get("data_root")
        if cached_root and Path(cached_root).resolve() != Path(args.data_root).resolve():
            raise SystemExit(
                f"特征缓存与数据目录不一致：{cache} 由 {cached_root} 生成，"
                f"当前 --data-root={args.data_root}。请加对应的 --dataset 或删除该缓存。"
            )
        print(f"Loaded cached features: {cache}")
        return obj["feats"], obj["labels"], 0.0
    classes = get_classes(args)
    dataset = CIFAR100Parquet(
        Path(args.data_root) / f"{split}.parquet", transform=preprocess, classes=classes
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    feats, labels, elapsed = extract_features(model, loader, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"feats": feats, "labels": labels, "data_root": str(args.data_root)}, cache
    )
    print(f"Saved features: {cache}")
    return feats, labels, elapsed


def few_shot_indices(labels, shots, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    labels_np = labels.numpy()
    n_classes = int(labels_np.max()) + 1
    for cls in range(n_classes):
        idx = np.where(labels_np == cls)[0]
        chosen.extend(rng.choice(idx, size=min(shots, len(idx)), replace=False))
    return np.array(sorted(chosen))


def few_shot_split_indices(labels, shots, val_shots, seed):
    """每类抽 shots 张训练 + val_shots 张验证，两份不重叠。"""
    rng = np.random.default_rng(seed)
    labels_np = labels.numpy()
    n_classes = int(labels_np.max()) + 1
    train_idx, val_idx = [], []
    for cls in range(n_classes):
        idx = np.where(labels_np == cls)[0]
        take = min(shots + val_shots, len(idx))
        chosen = rng.choice(idx, size=take, replace=False)
        train_idx.extend(chosen[:shots])
        val_idx.extend(chosen[shots:shots + val_shots])
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def topk_accuracy(proba, labels, k=5):
    order = np.argsort(-proba, axis=1)[:, :k]
    top1 = (order[:, 0] == labels).mean()
    top5 = (order == labels[:, None]).any(axis=1).mean()
    return top1, top5


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    model.eval()

    train_feats, train_labels, train_time = get_features(
        args, "train", model, preprocess, device
    )
    test_feats, test_labels, test_time = get_features(
        args, "test", model, preprocess, device
    )
    train_np = train_feats.numpy()
    test_np = test_feats.numpy()
    train_y = train_labels.numpy()
    test_y = test_labels.numpy()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.shots == 0:
        seeds = [0]  # full data is deterministic

    rows = []
    for seed in seeds:
        if args.shots == 0:
            idx = np.arange(len(train_y))
        else:
            idx = few_shot_indices(train_labels, args.shots, seed)
        clf = LogisticRegression(max_iter=1000, C=1.0)
        start = time.time()
        clf.fit(train_np[idx], train_y[idx])
        fit_time = time.time() - start
        proba = clf.predict_proba(test_np)
        top1, top5 = topk_accuracy(proba, test_y)
        print(
            f"shots={args.shots if args.shots else 'full'} seed={seed} "
            f"Top-1={top1:.4f} Top-5={top5:.4f} "
            f"feat_time={train_time + test_time:.1f}s fit={fit_time:.1f}s"
        )
        rows.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "model": args.model,
                "dataset": getattr(args, "dataset", "cifar100"),
                "method": "linear_probe",
                "shots": args.shots if args.shots else "full",
                "seed": seed,
                "n_train": len(idx),
                "top1": f"{top1:.4f}",
                "top5": f"{top5:.4f}",
                "feature_time_s": f"{(train_time + test_time):.1f}",
                "fit_time_s": f"{fit_time:.1f}",
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
