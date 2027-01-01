"""把 HuggingFace `tanganke/stanford_cars` 的分片 parquet 转成仓库统一的格式。

Stanford Cars 是第四个数据集，用来检验诊断规则的边界：196 类细粒度车型，
类名本身信息量低（"Audi S4 Sedan 2008" 这类），16 张图的类均值预期明显高于
零样本，属于「诊断量为正、应选任务特定头」的一侧。

源文件（下载到 data/cars_raw/）：
    https://hf-mirror.com/datasets/tanganke/stanford_cars/resolve/main/data/train-0000{0,1}-of-00002.parquet
    https://hf-mirror.com/datasets/tanganke/stanford_cars/resolve/main/data/test-0000{0,1}-of-00002.parquet

196 个类名不手抄，直接读 parquet 的 `huggingface` 元数据里的 `label.names`。

用法：
    python scripts/prepare_cars.py
"""

import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import pandas as pd
from PIL import Image

RAW = Path("data/cars_raw")
OUT = Path("data/cars")
SPLITS = ("train", "test")


def class_names(path):
    """从 parquet 的 huggingface 元数据里取出 ClassLabel 的类名列表。"""
    meta = pq.ParquetFile(path).schema_arrow.metadata or {}
    info = json.loads(meta[b"huggingface"])
    names = info["info"]["features"]["label"]["names"]
    if len(names) != 196:
        raise SystemExit(f"类名数量异常：{len(names)}（应为 196）")
    return names


def image_bytes(img):
    """img 是 HF Image 特征解出的 dict；统一转成 JPEG 字节。"""
    data = img["bytes"] if isinstance(img, dict) else img
    image = Image.open(io.BytesIO(data)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return {"bytes": buffer.getvalue(), "path": None}


def shards(split):
    found = sorted(RAW.glob(f"{split}-*-of-*.parquet"))
    if not found:
        raise SystemExit(f"缺少 {split} 分片：{RAW}")
    return found


def convert(split):
    files = shards(split)
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    print(f"{split}: {len(files)} 个分片，共 {total} 张")
    records = []
    for f in files:
        df = pd.read_parquet(f, columns=["image", "label"])
        records += [
            {"img": image_bytes(row["image"]), "fine_label": int(row["label"])}
            for _, row in df.iterrows()
        ]
        print(f"  {f.name} -> {len(df)}")
    out = pd.DataFrame(records)
    dst = OUT / f"{split}.parquet"
    out.to_parquet(dst, index=False)
    print(f"{split}: {len(out)} images -> {dst}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = class_names(shards("train")[0])
    (OUT / "classes.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"类名：{len(names)} 个，例如 {names[:2]}")
    for split in SPLITS:
        df = convert(split)
        counts = df["fine_label"].value_counts()
        print(
            f"  classes={counts.size} min/class={counts.min()} max/class={counts.max()}"
        )


if __name__ == "__main__":
    main()
