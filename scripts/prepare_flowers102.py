"""Convert the PaddleClas Flowers102 zip into the repo's parquet format.

The zip contains:
- flowers102/train_list.txt       1,020 images (10/class)
- flowers102/val_list.txt         1,020 images (10/class)
- flowers102/train_extra_list.txt 7,169 images (train + test)
- flowers102/flowers102_label_list.txt  102 class names

Training pool = train + val (20/class), so 16-shot is possible.
Test set = train_extra - train (6,149 images), matching the official test split.
"""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image


ZIP = Path("data/flowers102.zip")
OUT = Path("data/flowers102")
PREFIX = "flowers102/"


def read_list(zf, name):
    rows = []
    text = zf.read(PREFIX + name).decode("utf-8")
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            rows.append((parts[0], int(parts[1])))
    return rows


def read_classes(zf):
    text = zf.read(PREFIX + "flowers102_label_list.txt").decode("utf-8")
    classes = []
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            classes.append(parts[1])
    return classes


def image_bytes(zf, path):
    data = zf.read(PREFIX + path)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return {"bytes": buffer.getvalue(), "path": None}


def write_parquet(zf, rows, name):
    records = [
        {"img": image_bytes(zf, path), "fine_label": label}
        for path, label in rows
    ]
    df = pd.DataFrame(records)
    dst = OUT / f"{name}.parquet"
    df.to_parquet(dst, index=False)
    print(f"{name}: {len(df)} images -> {dst}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as zf:
        train = read_list(zf, "train_list.txt")
        val = read_list(zf, "val_list.txt")
        extra = read_list(zf, "train_extra_list.txt")
        classes = read_classes(zf)

        train_paths = {path for path, _ in train}
        test = [(path, label) for path, label in extra if path not in train_paths]
        train_pool = train + val

        print(f"classes={len(classes)} train={len(train)} val={len(val)} "
              f"train_pool={len(train_pool)} test={len(test)}")

        (OUT / "classes.json").write_text(
            json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_parquet(zf, train_pool, "train")
        write_parquet(zf, test, "test")


if __name__ == "__main__":
    main()
