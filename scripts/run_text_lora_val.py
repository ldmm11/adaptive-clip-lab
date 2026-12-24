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

# 交替训练（先视觉塔、后文本塔）单独一套文件，避免和上面的 30 行混淆
ALT_OUT = ROOT / "experiments/results/lora_text_alt_val.csv"
ALT_VAL_OUT = ROOT / "experiments/results/validation_text_alt.csv"
ALT_CURVE_OUT = ROOT / "experiments/results/curve_text_alt_val.csv"

# 等预算对照（20 轮）：交替 10+10 vs 联合 20，回答「交替是否只是因为每个塔只训了 5 轮才输」
EQB_OUT = ROOT / "experiments/results/lora_text_eqb_val.csv"
EQB_VAL_OUT = ROOT / "experiments/results/validation_text_eqb.csv"
EQB_CURVE_OUT = ROOT / "experiments/results/curve_text_eqb_val.csv"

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
    ("texttower", ["--text-lora", "--no-visual-lora", "--head-init", "text", "--freeze-head"], 10),
    ("dual_text", ["--text-lora", "--head-init", "text", "--freeze-head"], 10),
]

# 交替训练：两塔都注入，前 5 轮只训视觉塔、后 5 轮只训文本塔（同 10 轮预算）
ALT_CONFIGS = [
    ("alternate", ["--text-lora", "--head-init", "text", "--freeze-head", "--alternate-epochs", "5"], 10),
]

# 等预算对照：两组都是 20 轮总预算，交替组每个塔各拿 10 轮
EQB_CONFIGS = [
    ("joint20", ["--text-lora", "--head-init", "text", "--freeze-head"], 20),
    ("alternate20", ["--text-lora", "--head-init", "text", "--freeze-head", "--alternate-epochs", "10"], 20),
]


def tag_for(dataset, config, suffix=""):
    return f"lora_{SHORT[dataset]}_{config}{suffix}_val"


def done_pairs(val_path):
    if not Path(val_path).exists():
        return set()
    df = pd.read_csv(val_path)
    return {(r.method, int(r.seed)) for r in df.itertuples()}


def build_cmd(dataset, tag, extra, seed, epochs, out, val_out, curve_out):
    return [
        sys.executable, "-u", str(ROOT / "scripts/run_lora.py"),
        *DATA[dataset],
        "--shots", "16", "--lr", "1e-4", "--epochs", str(epochs),
        "--eval-every", "1", "--curve-test-limit", "300",
        *extra, "--seeds", str(seed), "--tag", tag,
        "--out", str(out), "--val-out", str(val_out), "--val-curve-out", str(curve_out),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--only", default="", help="只跑指定 tag（逗号分隔）")
    parser.add_argument(
        "--mode",
        choices=["text", "alt", "eqb"],
        default="text",
        help="text = 只调文本塔 / 双塔（30 run）；alt = 交替训练（10 run）；"
        "eqb = 20 轮等预算对照：联合 vs 交替 10+10（20 run）",
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    only = {t for t in args.only.split(",") if t.strip()}

    suffix = ""
    if args.mode == "alt":
        configs = ALT_CONFIGS
        datasets = ["cifar100", "flowers102", "dtd"]
        out, val_out, curve_out = ALT_OUT, ALT_VAL_OUT, ALT_CURVE_OUT
    elif args.mode == "eqb":
        configs = EQB_CONFIGS
        datasets = ["cifar100", "flowers102"]
        out, val_out, curve_out = EQB_OUT, EQB_VAL_OUT, EQB_CURVE_OUT
        suffix = "_eqb"
    else:
        configs = CONFIGS
        datasets = list(DATA)
        out, val_out, curve_out = OUT, VAL_OUT, CURVE_OUT

    todo = []
    for dataset in datasets:
        for config, extra, epochs in configs:
            tag = tag_for(dataset, config, suffix)
            if only and tag not in only:
                continue
            todo += [(dataset, tag, extra, epochs, s) for s in seeds]

    done = done_pairs(val_out)
    todo = [t for t in todo if (t[1], t[4]) not in done]
    print(f"todo={len(todo)} runs", flush=True)

    for i, (dataset, tag, extra, epochs, seed) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {tag} seed={seed}", flush=True)
        proc = subprocess.run(
            build_cmd(dataset, tag, extra, seed, epochs, out, val_out, curve_out), cwd=str(ROOT)
        )
        if proc.returncode != 0:
            print(f"FAILED {tag} seed={seed} (exit {proc.returncode})", flush=True)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
