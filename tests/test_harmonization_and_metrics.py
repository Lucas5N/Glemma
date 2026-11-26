from __future__ import annotations

import math
from collections import Counter

import pytest

from glemma.harmonization import (
    corpus_spacy_counter,
    corpus_stanza_counter,
    counter_v2,
    harmonize_records,
    harmonized_counts,
    normalize_lemma_punctuation,
    normalize_lemma_punctuation_v2,
    tokens_to_records,
    validate_mapping,
)
from glemma.metrics import distribution_metrics, distribution_metrics_extended
from glemma.nlp import Tok
from glemma.sample import SampleDoc, align_tokens, compare_models


def test_punctuation_normalization() -> None:
    # v1 (baseline invariata per compatibilita' checkpoint):
    assert normalize_lemma_punctuation("Casa(1)") == "casa"
    assert normalize_lemma_punctuation("..Casa(1)!") == "casa(1"  # bug storico noto: (1) prima di !
    assert normalize_lemma_punctuation("l'") == "l'"
    assert normalize_lemma_punctuation("m’") == "m’"
    # v2 corregge sia richiami con punteggiatura dopo (1) sia richiami troncati e apostrofi tipografici:
    assert normalize_lemma_punctuation_v2("..Casa(1)!") == "casa"
    assert normalize_lemma_punctuation_v2("fidia(1") == "fidia"
    assert normalize_lemma_punctuation_v2("m’") == "m'"


def test_harmonization_across_sentences_and_mwt() -> None:
    sp = [
        Tok("Della", "ADP", "di il", 0, 5, False, 0),
        Tok("casa", "NOUN", "casa", 6, 10, False, 0),
        Tok(".", "PUNCT", ".", 10, 11, True, 0),
    ]
    st = [
        Tok("Di", "ADP", "di", 0, 2, False, 0),
        Tok("la", "DET", "il", 2, 5, False, 0),
        Tok("casa", "NOUN", "casa", 6, 10, False, 0),
        Tok(".", "PUNCT", ".", 10, 11, False, 0),
        Tok("Di", "ADP", "di", 12, 14, False, 1),
        Tok("il", "DET", "il", 15, 17, False, 2),  # confine di frase diverso
    ]

    # Sample policy (across_sentences=True) fonde Di+il anche tra frasi
    rec_st = tokens_to_records(st)
    h_cross = harmonize_records(rec_st, "Stanza", across_sentences=True)
    c_cross, _ = harmonized_counts(h_cross)
    assert c_cross["di+la"] == 1
    assert c_cross["di+il"] == 1

    # Corpus policy (across_sentences=False) NON fonde tra frasi diverse
    c_sp = corpus_spacy_counter(sp)
    c_st = corpus_stanza_counter(st)
    assert c_sp["di+la"] == 1
    assert c_st["di+la"] == 1
    assert "di+il" not in c_st
    assert c_st["di"] == 1 and c_st["il"] == 1


def test_v2_handles_elided_prepositions_and_col() -> None:
    sp = [
        Tok("dell'", "ADP", "di il", 0, 5, False, 0),
        Tok("col", "ADP", "con il", 6, 9, False, 0),
        Tok("dei", "NOUN", "dio", 10, 13, False, 0),
    ]
    st = [
        Tok("di", "ADP", "di", 0, 2, False, 0),
        Tok("l'", "DET", "il", 2, 5, False, 0),
        Tok("con", "ADP", "con", 6, 9, False, 0),
        Tok("il", "DET", "il", 6, 9, False, 0),
        Tok("dei", "NOUN", "dio", 10, 13, False, 0),
    ]
    c_sp = counter_v2(sp, "spaCy", extended_preps=True, pos_guard_single=True)
    c_st = counter_v2(st, "Stanza", extended_preps=True, pos_guard_single=True)
    assert c_sp == Counter({"di+il": 1, "con+il": 1, "dio": 1})
    assert c_st == Counter({"di+il": 1, "con+il": 1, "dio": 1})


def test_alignment_and_validate_mapping() -> None:
    text = "Dalla casa."
    sp = [Tok("Dalla", "ADP", "da il", 0, 5, False, 0), Tok("casa", "NOUN", "casa", 6, 10, False, 0)]
    st = [Tok("Da", "ADP", "da", 0, 2, False, 0), Tok("la", "DET", "il", 2, 5, False, 0), Tok("casa", "NOUN", "casa", 6, 10, False, 0)]
    aligned, unaligned = align_tokens(sp, st)
    assert len(aligned) == 1 and aligned[0]["token"] == "casa"
    assert len(unaligned) == 1
    metrics, _, _ = compare_models(sp, st)
    assert metrics["pos_agreement"] == 1.0

    doc = SampleDoc("F1", "Titolo", "Autore", 1880, "T3", text, sp, st)
    stats, pairs = validate_mapping(doc, tokens_to_records(sp), tokens_to_records(st))
    assert stats["spacy_offsets_checked"] == stats["spacy_offsets_valid"] == 2
    assert stats["stanza_pairs"] == stats["stanza_pairs_matched"] == 1
    assert stats["exact_sequence_match"] is True
    assert len(pairs) == 1 and pairs[0]["matched"] is True


def test_distribution_metrics_edge_cases() -> None:
    empty = distribution_metrics(Counter(), Counter())
    assert math.isnan(empty["spearman_rho"]) and math.isnan(empty["js_distance"])

    identical = distribution_metrics(Counter({"a": 5, "b": 2}), Counter({"a": 5, "b": 2}))
    assert identical["spearman_rho"] == pytest.approx(1.0)
    assert identical["js_distance"] == pytest.approx(0.0)
    assert identical["js_divergence"] == pytest.approx(0.0)
    assert identical["top20_jaccard"] == pytest.approx(1.0)

    disjoint = distribution_metrics(Counter({"a": 3, "b": 1}), Counter({"c": 3, "d": 1}))
    assert disjoint["js_distance"] == pytest.approx(1.0)
    assert disjoint["js_divergence"] == pytest.approx(1.0)
    assert disjoint["top20_jaccard"] == pytest.approx(0.0)

    ext = distribution_metrics_extended(Counter({"a": 5, "b": 3, "x": 1}), Counter({"a": 5, "b": 3, "y": 1}))
    assert ext["spearman_shared"] == pytest.approx(1.0)
    assert ext["shared_vocabulary"] == 2
