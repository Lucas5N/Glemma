# Report Accademico GLemma (LaTeX)

Struttura modulare del report scientifico:
- `main.tex`: documento principale.
- `preamble.tex`: pacchetti e macro di intestazione (`\AuthorName`, `\CourseName`, `\UniversityName`).
- `sections/`: sezioni tematiche e appendici (`00`--`12`).
- `bibliography/references.bib`: riferimenti bibliografici BibTeX.
- `figures/`: figure utilizzate nel testo (storiche ed esperimenti `E2`--`E3`).

## Compilazione

    cd report
    pdflatex -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -interaction=nonstopmode main.tex
    pdflatex -interaction=nonstopmode main.tex
