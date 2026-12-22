"""CIFAR-100 data-efficiency runs under the validation protocol.

对 shots ∈ {1,2,4,8,16} 逐配置、逐 seed 跑「视觉 LoRA + 冻结文本头」，每类另留 16 张做
验证集并按 val Top-1 选轮，训练结束用完整测试集复评该轮权重。已存在的 (tag, seed)
会跳过，所以中断后重跑同一命令即可续跑。

用法：
    python scripts/run_shots_val.py
    python scripts/run_shots_val.py --shots 1,2,4 --seeds 0,1
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VALIDATION = ROOT / "experiments/results/validation_shots.csv"
OUT = ROOT / "experiments/results/shots_val.csv"
CURVE = ROOT / "experiments/results/curve_shots_val.csv"

SHOTS = [1, 2, 4, 8, 16]

COMMON = [
    "--dataset",
    "cifar100",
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
    parser.add_argument("--shots", default=",".join(str(s) for s in SHOTS))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    shots_list = [int(s) for s in args.shots.split(",") if s.strip()]

    done = done_pairs()
    todo = [
        (shots, seed)
        for shots in shots_list
        for seed in seeds
        if (f"lora_shots_val_s{shots}", seed) not in done
    ]
    print(f"todo={len(todo)} runs ({len(shots_list)} shot settings x {len(seeds)} seeds)")

    for i, (shots, seed) in enumerate(todo, 1):
        tag = f"lora_shots_val_s{shots}"
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run_lora.py"),
            *COMMON,
            "--shots",
            str(shots),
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
