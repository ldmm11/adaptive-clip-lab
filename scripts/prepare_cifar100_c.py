"""把官方 CIFAR-100-C 拆成项目可用的 parquet 目录。

CIFAR-100-C（Hendrycks & Dietterich 的 corruption benchmark）解压后是
15 个 `.npy`（shape 50000×32×32×3，uint8）加一个 `labels.npy`。每个 `.npy`
按 10,000 张分块堆叠 5 个严重度：第 s 档是 `arr[10000*(s-1):10000*s]`。

输出每个 (corruption, severity) 一个目录：
    data/cifar100_c/<corruption>_s<severity>/test.parquet   # 腐蚀后的测试集
    data/cifar100_c/<corruption>_s<severity>/train.parquet  # 指向干净训练集的硬链接

这样 `run_lora.py --data-root data/cifar100_c/gaussian_noise_s5` 就会在干净
16-shot 上适配、在腐蚀测试集上评测，正好是「干净训练、带噪部署」的场景。

用法：
    python scripts/prepare_cifar100_c.py                     # 全部 15×5
    python scripts/prepare_cifar100_c.py --severities 5      # 只做最严重的第 5 档
"""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/cifar100_c_raw/CIFAR-100-C")
CLEAN_TRAIN = Path("data/cifar100/train.parquet")
OUT = Path("data/cifar100_c")

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def encode(arr):
    """uint8 HWC 数组 → JPEG 字节（与 prepare_dtd.py 一致，q95）。"""
    image = Image.fromarray(arr)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return {"bytes": buffer.getvalue(), "path": None}


def write_split(records, dst, hardlink_train):
    df = pd.DataFrame(records)
    df.to_parquet(dst, index=False)
    if hardlink_train and not (dst.parent / "train.parquet").exists():
        os.link(CLEAN_TRAIN.resolve(), dst.parent / "train.parquet")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--severities", default="1,2,3,4,5")
    parser.add_argument("--raw", default=str(RAW))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    severities = [int(s) for s in args.severities.split(",") if s.strip()]

    raw, out = Path(args.raw), Path(args.out)
    labels = np.load(raw / "labels.npy")
    if labels.shape[0] != 50000:
        raise SystemExit(f"labels.npy 形状异常：{labels.shape}")

    for name in CORRUPTIONS:
        path = raw / f"{name}.npy"
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        arr = np.load(path)
        for sev in severities:
            block = arr[(sev - 1) * 10000: sev * 10000]
            records = [
                {"img": encode(block[i]), "fine_label": int(labels[(sev - 1) * 10000 + i])}
                for i in range(len(block))
            ]
            d = out / f"{name}_s{sev}"
            d.mkdir(parents=True, exist_ok=True)
            write_split(records, d / "test.parquet", hardlink_train=True)
            print(f"{d.name}: {len(records)} images")


if __name__ == "__main__":
    main()
