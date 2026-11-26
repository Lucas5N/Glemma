from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from glemma.cli import main
from glemma.config import CorpusExpectations


@dataclass
class _SpacyTok:
    text: str
    pos_: str
    lemma_: str
    idx: int
    is_punct: bool = False
    is_space: bool = False


class _StubSpacy:
    def __call__(self, text: str) -> list[_SpacyTok]:
        out, pos = [], 0
        for chunk in text.split(" "):
            if not chunk:
                pos += 1
                continue
            is_p = chunk in {".", ","}
            out.append(_SpacyTok(chunk, "PUNCT" if is_p else "NOUN", chunk.lower(), pos, is_p, False))
            pos += len(chunk) + 1
        return out


@dataclass
class _StanzaWord:
    text: str
    upos: str
    lemma: str
    start_char: int
    end_char: int


@dataclass
class _StanzaSent:
    words: list[_StanzaWord]


@dataclass
class _StanzaDoc:
    sentences: list[_StanzaSent]


class _StubStanza:
    def __call__(self, text: str) -> _StanzaDoc:
        words, pos = [], 0
        for chunk in text.split(" "):
            if not chunk:
                pos += 1
                continue
            is_p = chunk in {".", ","}
            words.append(_StanzaWord(chunk, "PUNCT" if is_p else "NOUN", chunk.lower(), pos, pos + len(chunk)))
            pos += len(chunk) + 1
        return _StanzaDoc([_StanzaSent(words)])


class _StubModels:
    spacy_nlp = _StubSpacy()
    stanza_nlp = _StubStanza()
    versions = {"spacy": "stub", "spacy_model": "stub", "stanza": "stub"}


class _StubProvider:
    def get(self) -> _StubModels:
        return _StubModels()


def test_end_to_end_mini_corpus_cli(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus_source"
    lvl1 = corpus_dir / "level1"
    lvl1.mkdir(parents=True)
    for name, body in (
        ("N1", "<p>Nel giardino antico della casa dormiva il gatto nero.</p>"),
        ("N2", "<p>Sulla collina alta correva il vento freddo della sera.</p>"),
    ):
        (lvl1 / f"{name}.xml").write_text(
            f'<?xml version="1.0" encoding="utf-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0">'
            f"<text><body>{body}</body></text></TEI>",
            encoding="utf-8",
        )
    (corpus_dir / "ELTeC-ita_metadata.tsv").write_text(
        "filename\txmlid\tauthor-name\ttitle\treference-year\tnumwords\ttime-slot\n"
        "N1\tI1\tAutore A\tRomanzo Uno\t1865\t9\tT2\n"
        "N2\tI2\tAutore B\tRomanzo Due\t1910\t9\tT4\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_run"
    exp = CorpusExpectations(
        documents=2, characters=None, words=None, enforce_reference_sample=False, check_references=False
    )
    rc = main(
        ["--project-dir", str(tmp_path), "--output-dir", str(out_dir), "--skip-figures"],
        expectations=exp,
        provider=_StubProvider(),
    )
    assert rc == 0
    assert (out_dir / "tables" / "corpus_metrics_aggregate.csv").is_file()
    assert (out_dir / "tables" / "sample_divergence_classification.csv").is_file()
    assert "pos_disagreements" in (out_dir / "tables" / "sample_divergence_classification.csv").read_text(encoding="utf-8")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "latest_full_corpus_run" in manifest["runs"]
