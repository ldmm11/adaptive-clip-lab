"""分类头配置的 val 协议补齐：CIFAR 随机头 / 文本头微调，Flowers 文本头可训练。

逐配置、逐 seed 跑；已存在的 (tag, seed) 自动跳过，可中断续跑。

用法：
    python scripts/run_head_val.py
    python scripts/run_head_val.py --seeds 2,3,4
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTS = {
    "cifar100": {
        "out": ROOT / "experiments/results/head_val.csv",
        "val": ROOT / "experiments/results/validation_cifar.csv",
    },
    "flowers102": {
        "out": ROOT / "experiments/results/head_flowers_val.csv",
        "val": ROOT / "experiments/results/validation_flowers.csv",
    },
}
CURVE = ROOT / "experiments/results/curve_head_val.csv"

CONFIGS = [
    (
        "lora_head_random_val",
        "cifar100",
        ["--head-init", "random", "--epochs", "10", "--val-shots", "16"],
    ),
    (
        "lora_head_textft1e4_val",
        "cifar100",
        ["--head-init", "text", "--head-lr", "1e-4", "--epochs", "10", "--val-shots", "16"],
    ),
    (
        "lora_head_textft1e2_val",
        "cifar100",
        ["--head-init", "text", "--head-lr", "1e-2", "--epochs", "10", "--val-shots", "16"],
    ),
    (
        "lora_flowers_textft1e4_val",
        "flowers102",
        [
            "--data-root",
            "data/flowers102",
            "--classes-json",
            "data/flowers102/classes.json",
            "--head-init",
            "text",
            "--head-lr",
            "1e-4",
            "--epochs",
            "10",
            "--val-shots",
            "4",
        ],
    ),
    (
        "lora_flowers_textft1e2_val",
        "flowers102",
        [
            "--data-root",
            "data/flowers102",
            "--classes-json",
            "data/flowers102/classes.json",
            "--head-init",
            "text",
            "--head-lr",
            "1e-2",
            "--epochs",
            "10",
            "--val-shots",
            "4",
        ],
    ),
]


def done_pairs(val_path):
    if not Path(val_path).exists():
        return set()
    df = pd.read_csv(val_path)
    return {(r.method, int(r.seed)) for r in df.itertuples()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    todo = []
    for tag, dataset, extra in CONFIGS:
        done = done_pairs(OUTS[dataset]["val"])
        for seed in seeds:
            if (tag, seed) not in done:
                todo.append((tag, dataset, extra, seed))
    print(f"todo={len(todo)} runs", flush=True)

    for i, (tag, dataset, extra, seed) in enumerate(todo, 1):
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run_lora.py"),
            "--dataset",
            dataset,
            "--shots",
            "16",
            "--lr",
            "1e-4",
            "--eval-every",
            "1",
            "--curve-test-limit",
            "300",
            *extra,
            "--seeds",
            str(seed),
            "--tag",
            tag,
            "--out",
            str(OUTS[dataset]["out"]),
            "--val-out",
            str(OUTS[dataset]["val"]),
            "--val-curve-out",
            str(CURVE),
        ]
        print(f"\n[{i}/{len(todo)}] {tag} seed={seed}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"FAILED {tag} seed={seed} (exit {proc.returncode})", flush=True)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
