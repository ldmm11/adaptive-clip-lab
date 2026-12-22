"""第三个数据集 DTD 的 val 协议实验驱动。

按 (tag, seed) 断点续跑：已出现在 validation_dtd.csv 里的组合自动跳过。
DTD：47 类，训练池 80/class（官方 train+val），测试 40/class（官方 test）；
协议与 CIFAR 一致：16 train + 16 val / 类，按 val Top-1 选 epoch，测试集只评一次。

包含：
- LoRA 4 个分类头配置（文本头冻结 / 文本头 1e-4 / 文本头 1e-2 / 随机头），10 epochs；
- CoOp 预算扫描 20 / 40 epochs；
- CLIP-Adapter 预算扫描 20 / 50 epochs。

用法：
    python scripts/run_dtd_val.py
    python scripts/run_dtd_val.py --seeds 0,1
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VAL_OUT = ROOT / "experiments/results/validation_dtd.csv"
CURVE_OUT = ROOT / "experiments/results/curve_dtd_val.csv"
LORA_OUT = ROOT / "experiments/results/lora_dtd_val.csv"
COOP_OUT = ROOT / "experiments/results/coop_val.csv"
ADAPTER_OUT = ROOT / "experiments/results/clip_adapter_val.csv"

DATA = [
    "--dataset",
    "dtd",
    "--data-root",
    "data/dtd",
    "--classes-json",
    "data/dtd/classes.json",
    "--shots",
    "16",
    "--val-shots",
    "16",
]

LORA_CONFIGS = [
    ("lora_dtd_textF_val", ["--head-init", "text", "--freeze-head", "--epochs", "10"]),
    ("lora_dtd_textft1e4_val", ["--head-init", "text", "--head-lr", "1e-4", "--epochs", "10"]),
    ("lora_dtd_textft1e2_val", ["--head-init", "text", "--head-lr", "1e-2", "--epochs", "10"]),
    ("lora_dtd_random_val", ["--head-init", "random", "--epochs", "10"]),
]
COOP_CONFIGS = [("coop_dtd_val20", "20"), ("coop_dtd_val40", "40")]
ADAPTER_CONFIGS = [("clip_adapter_dtd_val20", "20"), ("clip_adapter_dtd_val50", "50")]


def done_pairs(val_path):
    if not Path(val_path).exists():
        return set()
    df = pd.read_csv(val_path)
    return {(r.method, int(r.seed)) for r in df.itertuples()}


def build_cmd(kind, tag, extra, seed):
    if kind == "lora":
        return [
            sys.executable, "-u", str(ROOT / "scripts/run_lora.py"),
            *DATA, "--lr", "1e-4", "--eval-every", "1", "--curve-test-limit", "300",
            *extra, "--seeds", str(seed), "--tag", tag,
            "--out", str(LORA_OUT), "--val-out", str(VAL_OUT),
            "--val-curve-out", str(CURVE_OUT),
        ]
    if kind == "coop":
        return [
            sys.executable, "-u", str(ROOT / "scripts/run_coop.py"),
            *DATA, "--epochs", extra, "--optimizer", "adamw", "--lr", "2e-3",
            "--n-ctx", "16", "--eval-every", "1", "--seeds", str(seed), "--tag", tag,
            "--out", str(COOP_OUT), "--val-out", str(VAL_OUT), "--curve-out", str(CURVE_OUT),
        ]
    return [
        sys.executable, "-u", str(ROOT / "scripts/run_clip_adapter.py"),
        *DATA, "--epochs", extra, "--eval-every", "1", "--seeds", str(seed), "--tag", tag,
        "--out", str(ADAPTER_OUT), "--val-out", str(VAL_OUT), "--curve-out", str(CURVE_OUT),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument(
        "--only", default="", help="只跑指定 tag（逗号分隔）；默认全部"
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    only = {t for t in args.only.split(",") if t.strip()}

    todo = []
    for tag, extra in LORA_CONFIGS:
        todo += [("lora", tag, extra, s) for s in seeds]
    for tag, extra in COOP_CONFIGS:
        todo += [("coop", tag, extra, s) for s in seeds]
    for tag, extra in ADAPTER_CONFIGS:
        todo += [("adapter", tag, extra, s) for s in seeds]

    done = done_pairs(VAL_OUT)
    todo = [t for t in todo if (t[1], t[3]) not in done and (not only or t[1] in only)]
    print(f"todo={len(todo)} runs", flush=True)

    for i, (kind, tag, extra, seed) in enumerate(todo, 1):
        cmd = build_cmd(kind, tag, extra, seed)
        print(f"\n[{i}/{len(todo)}] {tag} seed={seed}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"FAILED {tag} seed={seed} (exit {proc.returncode})", flush=True)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
