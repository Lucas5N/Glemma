# Protocollo di Annotazione Gold Standard (E4)

- **Riferimento:** schema Universal Dependencies Italian (UD-ISDT) per UPOS e lemmatizzazione citazionale.
- **Strati:** 140 accordi allineati (`aligned_agreement`), 140 divergenze allineate (`aligned_divergence`), 80 gruppi MWT/tokenizzazione (`unaligned_mwt`).
- **Criteri:**
  1. Verbi: forma all'infinito (`essere`, `fare`, `andare`, anche per forme arcaiche/apocopate `frugar -> frugare`, `soglia -> solere`).
  2. Aggettivi e nomi flessi: maschile singolare (`candide -> candido`, `antiquarii -> antiquario`).
  3. Participi con funzione aggettivale/nominale nel contesto: annotare `ADJ`/`NOUN` e indicare `ambiguity_flag=participle_adj` se convenzione dipendente.
  4. Preposizioni articolate: annotare nella colonna `gold_lemma` la forma scomposta `prep+art` (es. `di+la`, `con+il`).
  5. Parole straniere: `gold_pos=X` (o POS d'origine con `ambiguity_flag=foreign`).
  6. Doppia annotazione: le righe con `double_annotation=True` (20%, 72 casi) vanno annotate indipendentemente in `annotator_2_*` per calcolare Cohen's kappa.
