"""对 paired_tests.md 的成对比较做 Holm 校正，作为多重比较的敏感性检查。

读取 `experiments/results/paired_tests.md` 中的 p(t) 列，按数据集分组
（CIFAR / Flowers / DTD 各为一族），计算 Holm 调整后的 p 值，输出
`experiments/results/paired_tests_holm.md`。

用法：
    python scripts/multiple_comparison.py
"""

from pathlib import Path

RESULTS = Path("experiments/results")


def holm(pvals):
    """返回与 pvals 同序的 Holm 调整 p 值。"""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        adjusted[idx] = running
    return adjusted


def main():
    text = (RESULTS / "paired_tests.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 10 or cells[0] == "数据集" or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            p = float(cells[7])
        except ValueError:
            continue
        rows.append(
            {
                "dataset": cells[0],
                "a": cells[1],
                "b": cells[2],
                "n": cells[3],
                "diff": cells[4],
                "ci": cells[5],
                "t": cells[6],
                "p": p,
                "wilcoxon": cells[8],
                "sig_raw": cells[9],
            }
        )

    out_rows = []
    for dataset in ("cifar100", "flowers102", "dtd"):
        sub = [r for r in rows if r["dataset"] == dataset]
        adj = holm([r["p"] for r in sub])
        for r, p_adj in zip(sub, adj):
            r = dict(r)
            r["p_holm"] = p_adj
            r["sig_holm_raw05"] = "是" if p_adj < 0.05 else "否"
            out_rows.append(r)

    lines = [
        "# 配对检验的 Holm 校正（敏感性检查）",
        "",
        "- 来源：`experiments/results/paired_tests.md` 的 p(t)；按数据集分组做 Holm 校正（每个数据集内所有成对比较为一族）。",
        "- 用途：回应「多重比较未校正」。主结论的稳健性看核心对比校正后是否仍显著；小差距的显著性不作为论据。",
        "- 注意：Holm 假设同族内检验独立或正相关，这里 100+ 对比较共享同一组 5 个 seed，校正偏保守；仅作参考。",
        "",
    ]

    for dataset in ("cifar100", "flowers102", "dtd"):
        sub = [r for r in out_rows if r["dataset"] == dataset]
        raw_sig = sum(1 for r in sub if r["sig_raw"] == "是")
        holm_sig = sum(1 for r in sub if r["sig_holm_raw05"] == "是")
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append(f"共 {len(sub)} 对比较；原始 p<0.05 显著 {raw_sig} 对；Holm 校正后仍显著 {holm_sig} 对。")
        lines.append("")
        lines.append("| A | B | 差值 | p(t) | p(Holm) | 原始显著 | 校正后显著 |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for r in sub:
            if r["sig_raw"] == "是":
                lines.append(
                    f"| {r['a']} | {r['b']} | {r['diff']} | {r['p']:.4f} | {r['p_holm']:.4f} | {r['sig_raw']} | {r['sig_holm_raw05']} |"
                )
        lines.append("")

    out_path = RESULTS / "paired_tests_holm.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")
    for dataset in ("cifar100", "flowers102", "dtd"):
        sub = [r for r in out_rows if r["dataset"] == dataset]
        raw_sig = sum(1 for r in sub if r["sig_raw"] == "是")
        holm_sig = sum(1 for r in sub if r["sig_holm_raw05"] == "是")
        print(f"{dataset}: {len(sub)} pairs, raw significant {raw_sig}, Holm significant {holm_sig}")


if __name__ == "__main__":
    main()
