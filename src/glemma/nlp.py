from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any, Optional, Sequence

from glemma.config import LOG, SPACY_MODEL, STANZA_LANG, STANZA_PROCESSORS


@dataclass(frozen=True, slots=True)
class Tok:
    """Token normalizzato, indipendente dal modello. ``lemma`` e' quello del modello (maiuscole incluse)."""
    surface: str
    pos: str
    lemma: str
    start: Optional[int]
    end: Optional[int]
    is_punct: bool = False
    sent: int = 0


@dataclass
class Models:
    spacy_nlp: Any
    stanza_nlp: Any
    versions: dict[str, str]


def runtime_versions() -> dict[str, str]:
    """Versioni delle librerie/modelli SENZA caricare i modelli (serve all'hash del checkpoint)."""
    out = {}
    for label, dist in (("spacy", "spacy"), ("spacy_model", SPACY_MODEL), ("stanza", "stanza")):
        try:
            out[label] = importlib_metadata.version(dist)
        except importlib_metadata.PackageNotFoundError:
            out[label] = "unknown"
    return out


def load_models(
    max_text_chars: int,
    download_stanza: bool = False,
    disable_spacy: Sequence[str] = (),
) -> Models:
    try:
        import spacy
        import stanza
        import torch
    except ImportError as exc:
        raise RuntimeError("spaCy/Stanza non installati") from exc

    gpu_available = torch.cuda.is_available()
    if gpu_available:
        device_name = torch.cuda.get_device_name(0)
        LOG.info("Accelerazione GPU attiva: %s", device_name)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            spacy.prefer_gpu()
            LOG.info("spaCy allocato su GPU")
        except Exception as exc:
            LOG.debug("spaCy su CPU (fallback): %s", exc)
    else:
        LOG.warning("Nessuna GPU CUDA rilevata: elaborazione su CPU")

    if download_stanza:
        LOG.info("Download del modello Stanza '%s'", STANZA_LANG)
        stanza.download(STANZA_LANG)
    try:
        nlp_spacy = spacy.load(SPACY_MODEL, disable=list(disable_spacy))
    except OSError as exc:
        raise RuntimeError(f"Modello spaCy '{SPACY_MODEL}' non installato") from exc
    nlp_spacy.max_length = max(nlp_spacy.max_length, max_text_chars + 1000)
    try:
        nlp_stanza = stanza.Pipeline(
            lang=STANZA_LANG,
            processors=STANZA_PROCESSORS,
            verbose=False,
            use_gpu=gpu_available,
        )
    except Exception as exc:
        raise RuntimeError(
            "Modello Stanza non disponibile: eseguire `uv run python src/glemma.py --download-models`"
        ) from exc
    return Models(nlp_spacy, nlp_stanza, runtime_versions())


class ModelProvider:
    """Caricamento pigro: i modelli si caricano solo se una fase li richiede davvero."""

    def __init__(
        self,
        max_text_chars: int,
        download: bool = False,
        disable_spacy: Sequence[str] = (),
    ) -> None:
        self.max_text_chars = max_text_chars
        self.download = download
        self.disable_spacy = tuple(disable_spacy)
        self._models: Optional[Models] = None

    def get(self) -> Models:
        if self._models is None:
            LOG.info("Caricamento modelli spaCy (%s) e Stanza (%s)...", SPACY_MODEL, STANZA_LANG)
            self._models = load_models(self.max_text_chars, self.download, self.disable_spacy)
        return self._models

    @property
    def loaded(self) -> bool:
        return self._models is not None


# --- Funzioni incluse in logic_fingerprint(): mantenere AST identico per compatibilita' checkpoint ---
def annotate_spacy(nlp: Any, text: str) -> list[Tok]:
    doc = nlp(text)
    return [
        Tok(t.text, t.pos_, t.lemma_, t.idx, t.idx + len(t.text), bool(t.is_punct), 0)
        for t in doc if not t.is_space
    ]


def _word_span(word: Any) -> tuple[Optional[int], Optional[int]]:
    """Offset di una parola Stanza; per le parole da MWT ripiega sul token genitore."""
    start, end = getattr(word, "start_char", None), getattr(word, "end_char", None)
    if start is None or end is None:
        parent = getattr(word, "parent", None)
        start = getattr(parent, "start_char", None) if start is None else start
        end = getattr(parent, "end_char", None) if end is None else end
    return start, end


def annotate_stanza(nlp: Any, text: str) -> list[Tok]:
    doc = nlp(text)
    tokens: list[Tok] = []
    for sent_index, sentence in enumerate(doc.sentences):
        for word in sentence.words:
            start, end = _word_span(word)
            tokens.append(Tok(word.text, word.upos or "", word.lemma or "", start, end, False, sent_index))
    return tokens
