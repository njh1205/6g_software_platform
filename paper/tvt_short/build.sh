#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d /Users/ning/texlive/2025/bin/universal-darwin ]; then
  PATH="/Users/ning/texlive/2025/bin/universal-darwin:$PATH"; export PATH
fi
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass1.log
bibtex main > build-bib.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass3.log
