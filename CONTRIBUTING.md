# Contribuire a GLemma

1. Non modificare né sovrascrivere i file di revisione manuale protetti in `data/processed/` (`lemma_divergences_manual_review.csv`, `lemma_review_sample_30.csv`).
2. Non modificare l'AST delle 7 funzioni tracciate da `logic_fingerprint()` nella pipeline baseline `v1` senza prevedere migrazione esplicita dei checkpoint o una nuova directory sperimentale.
3. Eseguire sempre la suite di test prima di proporre modifiche:

    .venv/bin/pytest -v
