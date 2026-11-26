"""GLemma: confronto spaCy / Stanza sulla lemmatizzazione dell'italiano (ELTeC-ita)."""

from glemma.checkpoint import analysis_config, config_hash_of, logic_fingerprint
from glemma.cli import main
from glemma.config import Context, CorpusExpectations, Paths, ValidationError
from glemma.harmonization import corpus_spacy_counter, corpus_stanza_counter, normalize_lemma_punctuation
from glemma.nlp import Tok, annotate_spacy, annotate_stanza

__all__ = [
    "Context",
    "CorpusExpectations",
    "Paths",
    "Tok",
    "ValidationError",
    "analysis_config",
    "annotate_spacy",
    "annotate_stanza",
    "config_hash_of",
    "corpus_spacy_counter",
    "corpus_stanza_counter",
    "logic_fingerprint",
    "main",
    "normalize_lemma_punctuation",
]
