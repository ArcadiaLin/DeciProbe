# 论文与排版

从[中文通读稿](draft.zh.md)进入。正文保留待验证项，最后一节的证据入口指向[理论](../theory/README.md)、[系统](../system/README.md)和[各阶段报告](../docs/experiments/README.md)。[讨论期间的案例与数据拆解](../docs/experiments/unified/paper-synthesis.md)保留提议时的表号，引用前应核对稿件版本。

[英文写作稿](draft.md)和 [LaTeX 工程](main.tex)是另一写作版本，未随中文稿自动同步。早期三层控制器的[叙事和公式](../archive/method/README.md)用于读旧实验。

## arXiv 打包

默认采用 **arXiv 预印本配置**（`acmart` 的 `sigconf,nonacm` 双栏，非双盲，保留页码，
无会议页眉与版权占位）：

- `make`：编译 `main.pdf`（离线运行，无需 root）。
- `make arxiv`：生成可直接上传 arXiv 的 `arxiv.tar.gz`。
- `make check`：核对正文页数（从 `\label{endofbody}` 读取，默认上限 12 页）与 PDF 体积（≤ 10 MB）。

[中文写作稿](draft.zh.md)和[旧版系统规格](../archive/method/README.md)均不参与 LaTeX 编译。

## 为什么有 vendor/acmart/

`vendor/acmart/` 里放了 ACM 官网 Primary Article Template 的
**acmart v2.20（2026-08-16）**。Makefile 通过 `TEXINPUTS` / `BSTINPUTS` 让 vendor
优先，不依赖系统是否安装了 `texlive-publishers` 或发行版打包的旧版 `acmart`；
系统那份只在 `vendor/` 缺失时兜底（`main.log` 里能看到实际加载的是哪一份）。

顺带的好处是：任何装了基础 TeX Live 的机器都能原样编译，不需要联网也不需要 root。
代价是升版要手动换一次文件。

按 acmart 的分发条款，`.cls` 必须与生成它的 `.dtx` / `.ins` 一同分发，所以那两个
源文件也在目录里 —— 它们不参与编译。

升级方式：从 <https://www.acm.org/publications/proceedings-template> 重新下载
`acmart-primary.zip`，取出 `acmart.cls`、`ACM-Reference-Format.bst`、
`acm-jdslogo.png`、`acmart.dtx`、`acmart.ins` 覆盖本目录，然后重新 `make` 复核。

## 参考文献

`refs.bib` 是**生成物**（已 gitignore），由 `tools/strip-notes.py` 从
`../references/refs.bib` 剥掉 `note` 字段而来。仓库约定每个 bib 条目带一条中文
`note` 说明它支撑哪个问题，而 `ACM-Reference-Format.bst` 会把 `note` 排进参考文献表，
pdflatex 遇到中文直接 fatal。文献元数据只在 `references/refs.bib` 里改。

## arXiv 打包与后续转会议投稿

`make arxiv` 会先确保 `main.pdf` / `main.bbl` 是最新的，然后生成 `arxiv.tar.gz`：

- 随包放入 `main.tex`、`main.bbl`，以及平铺到包根目录的 `acmart.cls` 和
  `ACM-Reference-Format.bst`（arXiv 后端不执行 Makefile，也不设 `TEXINPUTS`）。
- 若目录下存在 `sections/`（`.tex`）或 `figures/`（`.pdf/.png/.jpg/.jpeg/.eps`），
  会按原相对路径自动打包；其他自定义依赖文件可通过 `ARXIV_EXTRA` 传入。
- `main.tex` 首行带 `\pdfoutput=1`，强制 arXiv 走 `pdflatex`。

后续如果要转投 SIGMOD 等双盲会议，只需把 `main.tex` 顶部文档类切为
`\documentclass[sigconf,review,anonymous]{acmart}`，去掉 `printfolios=true`（`review`
已自带页码与行号），并人工核对双盲要求即可。
