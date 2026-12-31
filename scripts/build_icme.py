"""把 ICME 2027 压缩版（reports/P1_icme.md + 附录）编译成 IEEE 两栏 PDF。

ICME 2027 要求：6 页以内含图表与参考文献、US Letter、Times New Roman 10pt、
官方 IEEE SPS 模板。这里用 MiKTeX 的 IEEEtran（conference 选项）+ pdflatex，
pandoc 负责 Markdown → LaTeX，之后做三处针对两栏版式的改写：

1. pandoc 的 longtable 表 → 宽表 table*（跨栏）/ 窄表普通 tabular（栏内）；
2. 图片 → figure*（跨栏），保证折线图不被压成一栏宽；
3. 去掉 pandoc 在 longtable 里的 \\endhead 等只在长表里才有意义的命令。

用法（项目根目录）：
    python scripts/build_icme.py            # 主文 + 附录
    python scripts/build_icme.py --main     # 只编主文
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pypandoc

OUT = Path("reports/submission")
MAIN_MD = Path("reports/P1_icme.md")
APPX_MD = Path("reports/P1_icme_appendix.md")

HEADER = r"""
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\usepackage{array,calc}
\usepackage{booktabs}
\usepackage{float}
\usepackage{caption}
\captionsetup[table]{font=footnotesize,labelformat=empty,justification=raggedright,singlelinecheck=false}
\captionsetup[figure]{font=footnotesize,justification=raggedright,singlelinecheck=false}
\usepackage{graphicx}
\usepackage{url}
\usepackage{microtype}
\graphicspath{{reports/}{./}}
\setlength{\emergencystretch}{2em}
% pandoc 默认模板里定义的命令，自建前导时需要自己补上
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
"""

PREAMBLE = r"""\documentclass[conference,10pt,letterpaper]{IEEEtran}
\IEEEoverridecommandlockouts
"""


def pdflatex_path():
    env = Path(__import__("os").environ.get("MIKTEX_BIN", ""))
    candidates = [
        env if str(env) else None,
        Path(__import__("os").environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64"),
    ]
    for base in candidates:
        if base and (base / "pdflatex.exe").exists():
            return base / "pdflatex.exe"
    found = shutil.which("pdflatex")
    if found:
        return Path(found)
    raise SystemExit("找不到 pdflatex（装 MiKTeX 或用 MIKTEX_BIN 指定）")


def demote_longtables(tex):
    """longtable → 宽表 table* 或栏内 tabular。"""

    def repl(match):
        spec = re.sub(r"\s+", "", match.group(1))
        body = match.group(2)
        body = re.sub(r"\\(endhead|endfirsthead|endfoot|endlastfoot)\s*", "", body)
        body = body.replace("\\noalign{}", "")
        body = body.rstrip()
        ncols = len(re.findall(r"[lcrp]", spec))
        if ncols >= 5:
            return (
                "\\begin{table*}[t]\n\\centering\\footnotesize\n"
                f"\\begin{{tabular}}{{{spec}}}\n{body}\n\\end{{tabular}}\n\\end{{table*}}"
            )
        # 窄表用单栏浮动体并就地放置，否则表题与表体会被分到不同栏
        return (
            "\\begin{table}[H]\n\\centering\\footnotesize\n"
            f"\\begin{{tabular}}{{{spec}}}\n{body}\n\\end{{tabular}}\n\\end{{table}}"
        )

    # 列表头可能被折行，spec 里允许空白
    pattern = re.compile(
        r"\\begin\{longtable\}\[\]\{(.*?)\}\s*(?=\\(?:toprule|midrule|hline|bottomrule))"
        r"(.*?)\\end\{longtable\}",
        re.S,
    )
    return pattern.sub(repl, tex)


def widen_figures(tex):
    # 图片按版心宽度缩放，否则按原始像素尺寸排版会溢出到页边。
    # pandoc 输出 [keepaspectratio,alt={...}]，选项里含逗号，只能按左括号前缀插不按整串匹配。
    tex = tex.replace(
        "\\includegraphics[", "\\includegraphics[width=\\linewidth,height=0.45\\textheight,"
    )
    tex = tex.replace("\\includegraphics{", "\\includegraphics[width=\\linewidth]{")
    tex = tex.replace("\\begin{figure}", "\\begin{figure*}[t]")
    tex = tex.replace("\\begin{figure}[H]", "\\begin{figure*}[t]")
    tex = tex.replace("\\end{figure}", "\\end{figure*}")
    return tex


UNICODE_MAP = {
    "\u2212": "$-$", "\u00b1": "$\\pm$", "\u00d7": "$\\times$",
    "\u0394": "$\\Delta$", "\u03b1": "$\\alpha$", "\u03b7": "$\\eta$",
    "\u03c1": "$\\rho$", "\u2265": "$\\geq$", "\u2264": "$\\leq$",
    "\u2248": "$\\approx$", "\u2192": "$\\rightarrow$", "\u00b7": "$\\cdot$",
    "\u2014": "---", "\u2013": "--", "\u2019": "'", "\u2018": "`",
    "\u201c": "``", "\u201d": "''", "\u00a0": "~",
}


def sanitize(text):
    """pdflatex 只认 ASCII 数学，把正文里的 Unicode 符号换成等价写法。"""
    for src, dst in UNICODE_MAP.items():
        text = text.replace(src, dst)
    # 裸 % 会把 LaTeX 后面整行注释掉（摘要里 “74.77%” 就会截断），转义成 \%
    text = re.sub(r"(?<!\\)%", r"\\%", text)
    return text


def strip_heading_numbers(text):
    """IEEEtran 自动编号，Markdown 里手写的 “1.” “4.1” “A.” 要去掉，
    否则出现 “I. 1. …” “I. A. …”。"""
    return re.sub(
        r"^(#{1,3})\s+(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+", r"\1 ", text, flags=re.M
    )


def merge_table_captions(body):
    """把表题段落并进 table/table* 浮动体，避免表题与表体被分到不同栏。"""
    parts = re.split(r"(\\begin\{table\*?\}.*?\\end\{table\*?\})", body, flags=re.S)
    for i in range(1, len(parts), 2):
        prev = parts[i - 1]
        m = re.search(r"\n\n(Table [A-Z]?\d+:[^\n]*(?:\n(?!\s*\n)[^\n]*)*)\s*$", prev)
        if not m:
            continue
        caption = m.group(1).strip()
        parts[i - 1] = prev[: m.start()]
        parts[i] = re.sub(
            r"(\\begin\{table\*?\}\[[A-Za-z!]+\])",
            lambda mm: mm.group(1) + "\n\\caption*{" + caption + "}",
            parts[i],
            count=1,
        )
    return "".join(parts)


def format_references(body):
    """参考文献按 IEEE 版式：章节不编号、每条悬挂缩进、条目自带 [n] 标号。"""
    body = body.replace("\\section{References}", "\\section*{References}")
    return re.sub(
        r"(?m)^\[(\d+)\] ",
        r"\\noindent\\hangindent=1.6em\\hangafter=1 [\1] ",
        body,
    )


def build(md: Path, stem: str, appendix: bool = False):
    work = OUT / "icme"
    work.mkdir(parents=True, exist_ok=True)
    tex = work / f"{stem}.tex"

    body = pypandoc.convert_file(
        str(md),
        "latex",
        format="markdown+tex_math_dollars+pipe_tables",
        extra_args=["--wrap=none"],
    )

    header = work / "ieee_header.tex"
    header.write_text(HEADER, encoding="utf-8")

    title = ""
    author = ""
    abstract = ""
    text = md.read_text(encoding="utf-8")
    fm = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if fm:
        for line in fm.group(1).splitlines():
            key, _, value = line.partition(":")
            value = value.strip().strip('"')
            if key == "title":
                title = value
            elif key == "author":
                author = value
            elif key == "abstract":
                abstract = value
        body = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)
        body = strip_heading_numbers(body)
        body = pypandoc.convert_text(
            body,
            "latex",
            format="markdown+tex_math_dollars+pipe_tables",
            extra_args=["--wrap=none"],
        )

    # pandoc 在 Windows 上输出 CRLF，后面的正则都按 \n 写，先统一
    body = body.replace("\r\n", "\n")
    # pandoc 给每个表套了一个抑制表号的 \LTcaptype 组，宽表转 table* 后要整组去掉
    body = re.sub(r"\{\\def\\LTcaptype\{none\}[^\n]*\n", "", body)
    body = re.sub(r"\\end\{longtable\}\s*\}", r"\\end{longtable}", body)
    body = demote_longtables(body)
    body = merge_table_captions(body)
    body = widen_figures(body)
    body = format_references(body)
    body = sanitize(body)
    title, author, abstract = sanitize(title), sanitize(author), sanitize(abstract)

    abstract_block = (
        f"\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n" if abstract.strip() else ""
    )

    tex.write_text(
        PREAMBLE
        + f"\\title{{{title}}}\n\\author{{{author}}}\n"
        + f"\\input{{{header.resolve().as_posix()}}}\n"
        + "\\begin{document}\n\\maketitle\n"
        + abstract_block
        + body
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    pdflatex = pdflatex_path()
    for run in (1, 2):
        proc = subprocess.run(
            [str(pdflatex), "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={work.resolve()}", str(tex.resolve())],
            cwd=str(Path.cwd()),
            capture_output=True,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            log = (work / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
            errs = [ln for ln in log.splitlines() if ln.startswith("!") or "Error" in ln]
            raise SystemExit(f"pdflatex 第 {run} 次失败：\n" + "\n".join(errs[-15:]))
        print(f"[pdf ] {stem} pass {run} ok")

    built = work / f"{stem}.pdf"
    final = OUT / f"{stem}.pdf"
    shutil.copyfile(built, final)
    print(f"[pdf ] {final}")
    return final


def main():
    parser = argparse.ArgumentParser(description="编译 ICME 压缩版")
    parser.add_argument("--main", action="store_true", help="只编主文")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    build(MAIN_MD, "P1_icme")
    if not args.main:
        build(APPX_MD, "P1_icme_appendix", appendix=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
