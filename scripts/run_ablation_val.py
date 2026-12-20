"""Ablation runs (insertion / rank / alpha) under the validation protocol.

按 tag 逐配置、逐 seed 跑 CIFAR-100 的 LoRA 消融；已存在的 (tag, seed) 会跳过，
所以中断后重跑同一命令即可续跑。

用法：
    python scripts/run_ablation_val.py
    python scripts/run_ablation_val.py --seeds 0,1,2
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VALIDATION = ROOT / "experiments/results/validation_cifar.csv"
OUT = ROOT / "experiments/results/ablation_val.csv"
CURVE = ROOT / "experiments/results/curve_ablation.csv"

CONFIGS = [
    ("lora_abl_outproj_val", ["--targets", "out_proj"]),
    ("lora_abl_mlp_val", ["--targets", "c_fc", "c_proj"]),
    ("lora_abl_r2_val", ["--r", "2", "--alpha", "4"]),
    ("lora_abl_r4_val", ["--r", "4", "--alpha", "8"]),
    ("lora_abl_r16_val", ["--r", "16", "--alpha", "32"]),
    ("lora_abl_a8_val", ["--r", "8", "--alpha", "8"]),
    ("lora_abl_a32_val", ["--r", "8", "--alpha", "32"]),
]

COMMON = [
    "--dataset",
    "cifar100",
    "--shots",
    "16",
    "--val-shots",
    "16",
    "--epochs",
    "10",
    "--lr",
    "1e-4",
    "--head-lr",
    "1e-2",
    "--head-init",
    "text",
    "--freeze-head",
    "--eval-every",
    "1",
    "--curve-test-limit",
    "300",
]


def done_pairs():
    if not VALIDATION.exists():
        return set()
    df = pd.read_csv(VALIDATION)
    return {(r.method, int(r.seed)) for r in df.itertuples()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    done = done_pairs()
    todo = [
        (tag, extra, seed)
        for tag, extra in CONFIGS
        for seed in seeds
        if (tag, seed) not in done
    ]
    print(f"todo={len(todo)} runs ({len(CONFIGS)} configs x {len(seeds)} seeds, "
          f"skipped={len([1 for t, _ in CONFIGS for s in seeds if (t, s) in done])})")

    for i, (tag, extra, seed) in enumerate(todo, 1):
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run_lora.py"),
            *COMMON,
            *extra,
            "--seeds",
            str(seed),
            "--tag",
            tag,
            "--out",
            str(OUT),
            "--val-out",
            str(VALIDATION),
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
