# GLemma

Repository: `https://github.com/Lucas5N/Glemma`

**GLemma** (Sapienza Università di Roma — Corso di Digital Humanities, Prof. Julian Bogdani) analizza in modo sistematico e riproducibile le divergenze linguistiche e quantitative tra **spaCy** (`it_core_news_lg`) e **Stanza** (`it`) nell'elaborazione della narrativa letteraria italiana (**ELTeC-ita**, 70 romanzi XML-TEI, 1842--1926).

## Cosa fa e risultati principali verificati

- **Estrazione e diagnostica TEI-XML:** estrae il solo `<body>` di 70 romanzi verificati tramite SHA-256 (`33.142.275` caratteri, `5.486.084` parole separate da spazi; scarto mediano vs `numwords` pari a `1,611%`).
- **Esperimento preliminare (6 incipit x 2.000 caratteri):** `2.222` token allineati (`139` gruppi non allineati), accordo POS `94,28%`, lemma esatto `92,44%`, lemma case-insensitive `93,34%`; l'armonizzazione delle preposizioni articolate riduce lo scarto occorrenze da `123` (`2.006` vs `2.129`) a `21` (`2.006` vs `2.027`).
- **Corpus completo (70/70 romanzi):** `5.555.630` occorrenze armonizzate in spaCy vs `5.651.610` in Stanza (`+95.980`, `+1,73%`), distanza JS media `0,2252` per romanzo (`0,2028` aggregata), Jaccard Top-20 medio `0,9057` (`0,8182` aggregato), Spearman medio `0,5866` (`0,3239` sull'unione dei 129.676 lemmi aggregati; `0,9155` sui 56.570 lemmi condivisi).
- **Campione stratificato esteso (`E2`--`E3`, 140 estratti interni su tutti i 70 romanzi):** `45.204` token non-punteggiatura allineati (`94,23%` POS, `93,25%` lemma case-insensitive); la classe verbale (`VERB`) scende al `77,55%` di accordo nella lemmatizzazione, mentre il `74,41%` dei `3.075` gruppi non allineati riguarda preposizioni articolate/elise e il `14,86%` verbi enclitici MWT.

## Struttura del repository

    src/glemma/        Package modulare (config, corpus, nlp, sample, harmonization, metrics, checkpoint, reporting, experiments, cli)
    src/glemma.py      Entrypoint CLI retrocompatibile
    scripts/           Esecuzione esperimenti E1-E4 e generazione figure sperimentali
    tests/             Suite pytest (13 test unitari, regressione e integrazione offline)
    report/            Report accademico completo in LaTeX (main.tex -> main.pdf)
    results/           Tabelle, figure, run_metadata.json, manifest.json, results/experiments/
    data/annotations/  Linee guida e template Gold Standard stratificato (E4)

## Installazione e riproduzione

    git clone https://github.com/Lucas5N/Glemma.git
    cd Glemma
    uv sync --extra dev

1. **Modelli NLP esterni:**
   - Installare il modello italiano di spaCy (`it_core_news_lg==3.8.0`).
   - Scaricare le risorse italiane di Stanza:

         .venv/bin/python src/glemma.py --download-models --skip-sample --skip-full-corpus --skip-figures

2. **Corpus ELTeC-ita (non ridistribuito):** clonare o posizionare il repository ELTeC-ita (`CC BY 4.0` per il markup) in `corpus_source/` (`ELTeC-ita_metadata.tsv` e `level1/*.xml`).

## Esecuzione verificata

- **Suite di test (senza corpus né GPU):**

      .venv/bin/pytest -v

- **Pipeline su estrazione e campione preliminare (senza rielaborare i 70 romanzi):**

      .venv/bin/python src/glemma.py --skip-full-corpus

- **Pipeline completa riprendibile via checkpoint (`schema=2`, verificato su `text_sha256` e `config_hash`):**

      .venv/bin/python src/glemma.py

- **Esperimenti diagnostici e stratificati (`D1`, `E1`--`E4`) in directory separate:**

      .venv/bin/python scripts/run_experiments.py

## Limiti principali

- L'accordo inter-modello non misura l'accuratezza rispetto a una verità linguistica.
- La revisione manuale storica (30 casi) non è un campione statisticamente rappresentativo.
- `ELTeC-ita_metadata.tsv` presenta 5 errori di assegnazione `time-slot` rispetto a `reference-year` e 5 campi autore mancanti (documentati in `results/experiments/e1_metadata_audit.csv`).
- La distanza di Jensen-Shannon (`js_distance`, base 2) è la radice quadrata della divergenza (`js_divergence`).
- Nota sui risultati storici in `results/tables/sample_divergence_classification.csv`: gli artefatti storici conservano l'intestazione originale, mentre il codice revisionato in `src/glemma/` esporta correttamente `pos_disagreements`.

## Licenze

- **Codice:** licenza MIT (vedi `LICENSE`).
- **Corpus ELTeC-ita:** testi di pubblico dominio; codifica XML-TEI e metadati rilasciati sotto licenza CC BY 4.0 da COST Action CA16204 (`https://github.com/COST-ELTeC/ELTeC`).
