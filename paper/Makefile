# 论文编译与 arXiv 打包入口。
#
#   make          编译 main.pdf（latexmk 自动跑够 pdflatex/bibtex 的轮数）
#   make arxiv    生成可直接上传 arXiv 的 arxiv.tar.gz 源码包
#   make check    检查正文页数（默认 ≤ 12 页）与 PDF 体积（≤ 10 MB）
#   make watch    盯着源文件改动持续重编
#   make clean    删掉中间文件，保留 main.pdf
#   make distclean 连 main.pdf、refs.bib、arxiv.tar.gz 一起删
#
# 编译用的是 vendor/acmart/ 里的 acmart v2.20（2026-08-16），即 ACM 官网当前发的版本。
# 下面两行把 vendor 目录排在系统路径之前，不依赖本机是否安装或更新了 texlive-publishers；
# 系统那份只在 vendor/ 缺失时兜底。路径结尾的冒号是必须的：它表示"再接着找系统默认路径"。
export TEXINPUTS := $(CURDIR)/vendor/acmart:
export BSTINPUTS := $(CURDIR)/vendor/acmart:

MAIN       ?= main
ARXIV_TAR  ?= arxiv.tar.gz
# 可按需追加额外入包文件（如自定义 .sty 或根目录下其他 .tex）
ARXIV_EXTRA ?=
PAGELIMIT  ?= 12
# 10 MB（末尾不能带行内注释，make 会把空格一起算进变量）
SIZELIMIT  ?= 10485760

.PHONY: all arxiv check watch clean distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib
	latexmk -pdf -halt-on-error -interaction=nonstopmode $(MAIN).tex

# 论文用的 refs.bib 由仓库那份生成，不是第二份手维护的文献库。
# 剥掉 note 字段的理由见 tools/strip-notes.py 的注释：那是中文项目注解，
# ACM-Reference-Format.bst 会把它排进参考文献，pdflatex 直接编不过。
refs.bib: ../references/refs.bib tools/strip-notes.py
	python3 tools/strip-notes.py $< $@

# 打包 arXiv 源码包：
# - arXiv 后端直接跑 pdflatex，不会执行 Makefile 或 BibTeX，因此随包附带生成的 $(MAIN).bbl，
#   且不打包带中文 note 的 ../references/refs.bib。
# - 将 vendor/acmart 的 .cls/.bst 平铺到包根目录，避免 arXiv 环境没有设置 TEXINPUTS 或
#   系统 acmart 版本差异导致版面偏移。
# - 若存在 sections/（.tex）或 figures/（常见图片格式），按原相对路径一并收入。
arxiv: $(MAIN).pdf
	@set -eu; \
	stage=$$(mktemp -d); \
	trap 'rm -rf "$$stage"' EXIT; \
	cp "$(MAIN).tex" "$(MAIN).bbl" "$$stage/"; \
	cp vendor/acmart/acmart.cls vendor/acmart/ACM-Reference-Format.bst "$$stage/"; \
	if [ -d sections ]; then \
	  find sections -type f -name '*.tex' -exec cp --parents {} "$$stage/" \;; \
	fi; \
	if [ -d figures ]; then \
	  find figures -type f \( -name '*.pdf' -o -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o -name '*.eps' \) -exec cp --parents {} "$$stage/" \;; \
	fi; \
	for f in $(ARXIV_EXTRA); do \
	  cp --parents "$$f" "$$stage/"; \
	done; \
	tar -czf "$(ARXIV_TAR)" -C "$$stage" .; \
	if grep -rq '\\citeneeded{' "$$stage" --include='*.tex' 2>/dev/null; then \
	  echo "WARN: 打包的 .tex 中仍存在 \\citeneeded{...} 占位标记"; \
	fi; \
	echo "已生成 $(ARXIV_TAR)（$$(stat -c %s "$(ARXIV_TAR)") 字节）："; \
	tar -tzf "$(ARXIV_TAR)" | sed 's|^\./||' | grep -v '^$$' | sort

watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

# 页数从 main.aux 里 \label{endofbody} 的页码读，而不是数 PDF 总页数 ——
# 参考文献与附录不计入正文页数。
check: $(MAIN).pdf
	@body=$$(sed -n 's/.*\\newlabel{endofbody}{{[^}]*}{\([0-9]*\)}.*/\1/p' $(MAIN).aux); \
	if [ -z "$$body" ]; then \
	  echo "FAIL: main.aux 里没有 endofbody 标签，正文页数无法核对"; exit 1; fi; \
	size=$$(stat -c %s $(MAIN).pdf); \
	echo "正文 $$body 页（上限 $(PAGELIMIT)），PDF $$size 字节（上限 $(SIZELIMIT)）"; \
	fail=0; \
	[ "$$body" -le $(PAGELIMIT) ] || { echo "FAIL: 正文超出 $(PAGELIMIT) 页"; fail=1; }; \
	[ "$$size" -le $(SIZELIMIT) ] || { echo "FAIL: PDF 超出 10 MB"; fail=1; }; \
	exit $$fail

clean:
	latexmk -c $(MAIN).tex

distclean:
	latexmk -C $(MAIN).tex
	rm -f refs.bib $(ARXIV_TAR)
