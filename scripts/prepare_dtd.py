"""Convert the HuggingFace `tanganke/dtd` parquet files into the repo's parquet format.

`tanganke/dtd` packs the official DTD splits as:
- train.parquet  3,760 images = official train (1,880) + official val (1,880), 80/class
- test.parquet   1,880 images = official test, 40/class

Training pool = train + val (80/class), so 16-shot + 16-val per class is possible.
Test set = official test (40/class).

Source files (downloaded to data/dtd_raw/):
    https://hf-mirror.com/datasets/tanganke/dtd/resolve/main/data/train-00000-of-00001.parquet
    https://hf-mirror.com/datasets/tanganke/dtd/resolve/main/data/test-00000-of-00001.parquet

Usage:
    python scripts/prepare_dtd.py
"""

import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image


RAW = Path("data/dtd_raw")
OUT = Path("data/dtd")

# tanganke/dtd 的 class_label 顺序（0..46），与 DTD 官方类名一致。
CLASSES = [
    "banded", "blotchy", "braided", "bubbly", "bumpy", "chequered",
    "cobwebbed", "cracked", "crosshatched", "crystalline", "dotted",
    "fibrous", "flecked", "freckled", "frilly", "gauzy", "grid",
    "grooved", "honeycombed", "interlaced", "knitted", "lacelike",
    "lined", "marbled", "matted", "meshed", "paisley", "perforated",
    "pitted", "pleated", "polka-dotted", "porous", "potholed", "scaly",
    "smeared", "spiralled", "sprinkled", "stained", "stratified",
    "striped", "studded", "swirly", "veined", "waffled", "woven",
    "wrinkled", "zigzagged",
]


def image_bytes(img):
    """img 是 HF Image 特征解出的 dict（bytes / path）；统一转成 JPEG 字节。"""
    data = img["bytes"] if isinstance(img, dict) else img
    image = Image.open(io.BytesIO(data)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return {"bytes": buffer.getvalue(), "path": None}


def convert(name):
    src = RAW / f"{name}.parquet"
    df = pd.read_parquet(src)
    records = [
        {"img": image_bytes(row["image"]), "fine_label": int(row["label"])}
        for _, row in df.iterrows()
    ]
    out = pd.DataFrame(records)
    dst = OUT / f"{name}.parquet"
    out.to_parquet(dst, index=False)
    print(f"{name}: {len(out)} images -> {dst}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classes.json").write_text(
        json.dumps(CLASSES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name in ("train", "test"):
        df = convert(name)
        counts = df["fine_label"].value_counts()
        print(f"  classes={counts.size} min/class={counts.min()} max/class={counts.max()}")


if __name__ == "__main__":
    main()
