"""把 reports/P1_draft.md 转成投稿用的 PDF 与 docx。

PDF 走标准 LaTeX 工具链：pandoc 生成带模板的 .tex，MiKTeX 的 xelatex 编译两次
（第一次写 .aux，第二次解页码/交叉引用）。docx 由 pandoc 直接生成，公式为 Word
原生公式（OMML），表格为 Word 表格。

源文件不做任何修改；清洗（去内部备注、待办、Artifact 路径）只在生成的中间文件里做。

用法（项目根目录）：
    python scripts/build_submission.py            # 生成 pdf + docx
    python scripts/build_submission.py --pdf      # 只生成 pdf
    python scripts/build_submission.py --docx     # 只生成 docx

依赖：pypandoc_binary（自带 pandoc 3.x）、MiKTeX（xelatex）。
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pypandoc

SRC = Path("reports/P1_draft.md")
OUT = Path("reports/submission")
STEM = "P1_draft"
TITLE = "When Does the Language Prior Help? A Study of Few-Shot CLIP Adaptation"

MATH_FORMAT = "markdown+tex_math_dollars+pipe_tables"

TEX_VARS = [
    "-V", "documentclass=article",
    "-V", "fontsize=11pt",
    "-V", "geometry:margin=1in",
    "-V", "geometry:paperwidth=8.5in",
    "-V", "geometry:paperheight=11in",
    "-V", "mainfont=Times New Roman",
    "-V", "monofont=Consolas",
    "-V", "colorlinks=true",
    "-V", "linkcolor=black",
    "-V", "urlcolor=black",
    "-V", "citecolor=black",
    "-V", "lang=en-US",
]


def xelatex_path():
    """找 MiKTeX 的 xelatex；找不到就报错说明怎么装。"""
    env = os.environ.get("MIKTEX_BIN")
    candidates = [
        Path(env) if env else None,
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64"),
    ]
    for base in candidates:
        if base and (base / "xelatex.exe").exists():
            return base / "xelatex.exe"
    found = shutil.which("xelatex")
    if found:
        return Path(found)
    raise SystemExit(
        "找不到 xelatex。装 MiKTeX：winget install --id MiKTeX.MiKTeX -e，"
        "或用环境变量 MIKTEX_BIN 指定 bin 目录。"
    )


def clean_markdown(text):
    """生成投稿版 Markdown：删内部备注，保留全部论文内容。"""
    lines = text.splitlines()

    # 1) 开头的 "> 版本：…" 元信息块
    start = 0
    while start < len(lines) and (lines[start].startswith(">") or not lines[start].strip()):
        start += 1
    lines = lines[start:]

    # 2) 文末「待办（写作层面）」整节
    kept = []
    skipping = False
    for line in lines:
        if line.startswith("## 待办"):
            skipping = True
            continue
        if not skipping:
            kept.append(line)

    text = "\n".join(kept)

    # 3) 其余引用块（参考文献前的内部说明）
    text = re.sub(r"^> .*$", "", text, flags=re.M)

    # 4) 正文里指向内部脚本/数据路径的句子（这些句子总在行末，路径里的点会打断按句号切分）
    text = re.sub(r"[ \t]*Artifacts?:.*$", "", text, flags=re.M)

    # 5) 图片保留路径但去掉 alt 文本里的“Figure N”，避免与下方正式图注重复
    text = re.sub(r"!\[Figure\s*[0-9A-B]+\]\(([^)]+)\)", r"![](\1)", text)

    # 5b) 图注并入图片：把紧跟图片的 "**Figure N: …** …" 段落并进 alt 文本，
    #     这样 LaTeX 里图片与图注是同一个浮动体，正文可以把页面填满而图注不会走散
    text = merge_figure_captions(text)

    # 6) 标题改成正式题目（去掉 “P1 Draft —” 前缀）
    text = re.sub(r"^# .*$", f"# {TITLE}", text, count=1, flags=re.M)

    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def merge_figure_captions(text):
    """把「图片 + 空行 + 加粗图注」合成为带图注的图片。"""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        image = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", lines[i])
        has_caption = (
            image
            and i + 2 < len(lines)
            and not lines[i + 1].strip()
            and lines[i + 2].startswith("**Figure ")
        )
        if has_caption:
            path = image.group(1)
            caption = re.sub(r"\*\*(.+?)\*\*", r"\1", lines[i + 2].strip())
            caption = caption.replace("[", r"\[").replace("]", r"\]")
            out.append(f"![{caption}]({path})")
            i += 3
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def use_unnumbered_captions(tex_path):
    """图注文字里已写死 “Figure N:”，改用 \\caption* 避免 LaTeX 再自动加编号。"""
    text = tex_path.read_text(encoding="utf-8")
    text = text.replace("\\caption{", "\\caption*{")
    tex_path.write_text(text, encoding="utf-8")


def polish_docx(path):
    """用 Word 把 pandoc 默认样式调成投稿版式（字体、字号、页边距）。

    只用 Word 的样式接口，不重建内容；pandoc 生成的结构（表格、图片、公式）原样保留。
    """
    ps = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
    $doc = $word.Documents.Open('{path.resolve()}')
    foreach ($s in $doc.Sections) {{
        $s.PageSetup.TopMargin = 72
        $s.PageSetup.BottomMargin = 72
        $s.PageSetup.LeftMargin = 72
        $s.PageSetup.RightMargin = 72
    }}
    $normal = $doc.Styles.Item(-1)
    $normal.Font.Name = 'Times New Roman'
    $normal.Font.Size = 11
    $normal.ParagraphFormat.SpaceAfter = 6
    $normal.ParagraphFormat.LineSpacingRule = 0
    foreach ($spec in @(@(-2, 14), @(-3, 12), @(-4, 11))) {{
        $st = $doc.Styles.Item($spec[0])
        $st.Font.Name = 'Times New Roman'
        $st.Font.Size = $spec[1]
        $st.Font.Bold = $true
        $st.Font.Italic = $false
        $st.Font.Color = 0
    }}
    $doc.Save()
    $doc.Close($false)
}} finally {{
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}}
Write-Output 'docx styled'
"""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"[warn] Word 样式调整失败（文件仍可用）：{proc.stderr.strip()[:300]}")


def build_docx(md_path):
    out = OUT / f"{STEM}.docx"
    pypandoc.convert_file(
        str(md_path),
        "docx",
        outputfile=str(out),
        format=MATH_FORMAT,
        extra_args=[f"--resource-path={SRC.parent}", "--wrap=none"],
    )
    polish_docx(out)
    print(f"[docx] {out}")
    return out


LATEX_HEADER = r"""
\usepackage{float}
\usepackage{caption}
\captionsetup{font=small,justification=raggedright,singlelinecheck=false,labelformat=empty}
\floatplacement{figure}{htbp}
\usepackage[section]{placeins}
\usepackage{microtype}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.05}
"""


def build_pdf(md_path):
    tex_dir = OUT / "latex"
    tex_dir.mkdir(parents=True, exist_ok=True)
    tex = tex_dir / f"{STEM}.tex"
    header = tex_dir / "header.tex"
    header.write_text(LATEX_HEADER, encoding="utf-8")

    pypandoc.convert_file(
        str(md_path),
        "latex",
        outputfile=str(tex),
        format=MATH_FORMAT,
        extra_args=[
            "-s",
            *TEX_VARS,
            "--include-in-header",
            str(header.resolve()),
            f"--resource-path={SRC.parent}",
        ],
    )

    xelatex = xelatex_path()
    use_unnumbered_captions(tex)
    for run in (1, 2):
        proc = subprocess.run(
            [
                str(xelatex),
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tex_dir.resolve()}",
                str(tex.resolve()),
            ],
            cwd=str(SRC.parent.resolve()),  # 图片路径相对 reports/
            capture_output=True,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            log = tex_dir / f"{STEM}.log"
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            raise SystemExit(
                f"xelatex 第 {run} 次编译失败，日志末尾：\n" + "\n".join(tail)
            )
        print(f"[pdf ] xelatex pass {run} ok")

    built = tex_dir / f"{STEM}.pdf"
    final = OUT / f"{STEM}.pdf"
    shutil.copyfile(built, final)
    print(f"[pdf ] {final}")
    return final


def main():
    parser = argparse.ArgumentParser(description="导出投稿版 pdf / docx")
    parser.add_argument("--pdf", action="store_true", help="只生成 pdf")
    parser.add_argument("--docx", action="store_true", help="只生成 docx")
    args = parser.parse_args()
    want_pdf = args.pdf or not args.docx
    want_docx = args.docx or not args.pdf

    OUT.mkdir(parents=True, exist_ok=True)
    md_path = OUT / "_submission.md"
    md_path.write_text(clean_markdown(SRC.read_text(encoding="utf-8")), encoding="utf-8")

    if want_docx:
        build_docx(md_path)
    if want_pdf:
        build_pdf(md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
