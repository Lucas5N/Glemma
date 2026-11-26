# Report Accademico GLemma (LaTeX)

Documento unico pronto per la modifica: `main.tex`.
Figure in `figures/` e bibliografia in `bibliography/references.bib`.

## Compilazione

    cd report
    pdflatex -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
