
## Compilazione

    cd report
    pdflatex -interaction=nonstopmode Glemma.tex
    bibtex main
    pdflatex -interaction=nonstopmode Glemma.tex
    pdflatex -interaction=nonstopmode Glemma.tex
