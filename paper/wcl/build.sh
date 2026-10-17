#!/bin/zsh
# One-command build of the WCL letter.
export PATH=/Users/ning/texlive/2025/bin/universal-darwin:$PATH
cd "$(dirname "$0")" || exit 1
pdflatex -interaction=nonstopmode main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex | tail -3
