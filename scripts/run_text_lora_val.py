"""文本塔 LoRA 消融：直接回答「为什么不调文本塔」这一审稿人问题。

与主表共用同一套协议（16 shot、val 选轮、10 epochs、5 seeds、同一划分），只换适配位置：
- `texttower`：只给文本塔注入 LoRA（视觉塔完全冻结），文本原型每次前向重算；
- `dual`：视觉塔 + 文本塔都注入 LoRA，文本原型同样每次前向重算。
两者都冻结分类器本身（头不持有权重），因此对照对象是主表的「视觉 LoRA + 文本头冻结」。

共 2 配置 × 3 数据集 × 5 seeds = 30 run，按 (tag, seed) 断点续跑。

结果 CSV 的 schema 与 `run_lora.py` 完全一致（不新增列），配置差异只体现在 method 列
（`lora_cifar_texttower_val` / `lora_cifar_dual_text_val`），这样旧的 validation_*.csv
不会被写坏；参数量的差异记录在 trainable_params 里。

用法：
    python scripts/run_text_lora_val.py
    python scripts/run_text_lora_val.py --seeds 0,1
    python scripts/run_text_lora_val.py --only lora_cifar_dual_text_val
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments/results/lora_text_lora_val.csv"
VAL_OUT = ROOT / "experiments/results/validation_text_lora.csv"
CURVE_OUT = ROOT / "experiments/results/curve_text_lora_val.csv"

DATA = {
    "cifar100": [
        "--dataset", "cifar100",
        "--data-root", "data/cifar100",
        "--val-shots", "16",
    ],
    "flowers102": [
        "--dataset", "flowers102",
        "--data-root", "data/flowers102",
        "--classes-json", "data/flowers102/classes.json",
        "--val-shots", "4",
    ],
    "dtd": [
        "--dataset", "dtd",
        "--data-root", "data/dtd",
        "--classes-json", "data/dtd/classes.json",
        "--val-shots", "16",
    ],
}

SHORT = {"cifar100": "cifar", "flowers102": "flowers", "dtd": "dtd"}

CONFIGS = [
    ("texttower", ["--text-lora", "--no-visual-lora", "--head-init", "text", "--freeze-head"]),
    ("dual_text", ["--text-lora", "--head-init", "text", "--freeze-head"]),
]


def tag_for(dataset, config):
    return f"lora_{SHORT[dataset]}_{config}_val"


def done_pairs(val_path):
    if not Path(val_path).exists():
        return set()
    df = pd.read_csv(val_path)
    return {(r.method, int(r.seed)) for r in df.itertuples()}


def build_cmd(dataset, tag, extra, seed):
    return [
        sys.executable, "-u", str(ROOT / "scripts/run_lora.py"),
        *DATA[dataset],
        "--shots", "16", "--lr", "1e-4", "--epochs", "10",
        "--eval-every", "1", "--curve-test-limit", "300",
        *extra, "--seeds", str(seed), "--tag", tag,
        "--out", str(OUT), "--val-out", str(VAL_OUT), "--val-curve-out", str(CURVE_OUT),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--only", default="", help="只跑指定 tag（逗号分隔）")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    only = {t for t in args.only.split(",") if t.strip()}

    todo = []
    for dataset in DATA:
        for config, extra in CONFIGS:
            tag = tag_for(dataset, config)
            if only and tag not in only:
                continue
            todo += [(dataset, tag, extra, s) for s in seeds]

    done = done_pairs(VAL_OUT)
    todo = [t for t in todo if (t[1], t[3]) not in done]
    print(f"todo={len(todo)} runs", flush=True)

    for i, (dataset, tag, extra, seed) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {tag} seed={seed}", flush=True)
        proc = subprocess.run(build_cmd(dataset, tag, extra, seed), cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"FAILED {tag} seed={seed} (exit {proc.returncode})", flush=True)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
