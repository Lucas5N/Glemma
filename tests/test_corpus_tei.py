from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from glemma.config import CorpusExpectations, Paths, ValidationError
from glemma.corpus import (
    build_catalog,
    build_corpus_df,
    index_level1_xml,
    load_or_extract_texts,
    read_metadata,
    tei_text_extractor,
    validate_texts,
)


def _write_xml(path: Path, body: str, ns: bool = True) -> None:
    xmlns = ' xmlns="http://www.tei-c.org/ns/1.0"' if ns else ""
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?><TEI{xmlns}><teiHeader><fileDesc/></teiHeader>'
        f"<text><front><p>Prefazione esclusa</p></front><body>{body}</body></text></TEI>",
        encoding="utf-8",
    )


def test_tei_extractor_namespaces_and_unicode(tmp_path: Path) -> None:
    xml_ns = tmp_path / "doc1.xml"
    _write_xml(xml_ns, "<head>Cap. I</head><p>L\u2019anima dell\u2019uomo è antica.</p>", ns=True)
    text = tei_text_extractor(xml_ns)
    assert "Prefazione esclusa" not in text
    assert text == "Cap. I L\u2019anima dell\u2019uomo è antica."

    xml_plain = tmp_path / "doc2.xml"
    _write_xml(xml_plain, "<div>Testo senza paragrafi</div>", ns=False)
    assert tei_text_extractor(xml_plain) == "Testo senza paragrafi"


def test_tei_extractor_errors(tmp_path: Path) -> None:
    bad = tmp_path / "malformed.xml"
    bad.write_text("<TEI><text><body><p>rotto", encoding="utf-8")
    with pytest.raises(Exception):
        tei_text_extractor(bad)

    no_body = tmp_path / "nobody.xml"
    no_body.write_text("<TEI><text><front><p>x</p></front></text></TEI>", encoding="utf-8")
    with pytest.raises(ValueError, match="body"):
        tei_text_extractor(no_body)

    empty_body = tmp_path / "empty.xml"
    _write_xml(empty_body, "   \n  ")
    with pytest.raises(ValueError, match="Nessun testo"):
        tei_text_extractor(empty_body)


def test_metadata_indexing_and_reextraction(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    paths.corpus_dir.mkdir(parents=True)
    paths.level1_dir.mkdir(parents=True)
    paths.ensure_dirs()

    _write_xml(paths.level1_dir / "D1.xml", "<p>Uno due tre.</p>")
    _write_xml(paths.level1_dir / "D2.xml", "<p>Quattro cinque.</p>")
    _write_xml(paths.level1_dir / "EXTRA.xml", "<p>Ignorato.</p>")

    tsv = (
        "filename\txmlid\tauthor-name\ttitle\treference-year\tnumwords\ttime-slot\n"
        "D1\tID1\tAutore A\tTitolo Uno\t1860\t3\tT2\n"
        "D2\tID2\tAutore B\tTitolo Due\t1905\t2\tT4\n"
    )
    paths.metadata_tsv.write_text(tsv, encoding="utf-8")

    exp = CorpusExpectations(documents=2, characters=None, words=None, enforce_reference_sample=False, check_references=False)
    meta = read_metadata(paths, exp)
    idx = index_level1_xml(paths, meta["filename"].tolist())
    assert list(idx) == ["D1", "D2"]

    texts, src = load_or_extract_texts(paths, ["D1", "D2"], idx, force=False, expectations=exp)
    assert src == "xml"
    validate_texts(texts, ["D1", "D2"], exp)
    catalog = build_catalog(meta, texts)
    corpus = build_corpus_df(texts, catalog)
    assert corpus["words"].tolist() == [3, 2]

    # Seconda lettura deve riusare jsonl+xml_verified
    _, src2 = load_or_extract_texts(paths, ["D1", "D2"], idx, force=False, expectations=exp)
    assert src2 == "jsonl+xml_verified"

    # Modifica di D1.xml invalida l'hash XML e aggiorna la cache con backup
    _write_xml(paths.level1_dir / "D1.xml", "<p>Uno due tre quattro.</p>")
    texts3, src3 = load_or_extract_texts(paths, ["D1", "D2"], idx, force=False, expectations=exp)
    assert src3 == "jsonl+xml_updated"
    assert texts3.set_index("filename").loc["D1", "words"] == 4


def test_duplicate_metadata_rejected(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    paths.corpus_dir.mkdir(parents=True)
    paths.metadata_tsv.write_text(
        "filename\txmlid\tauthor-name\ttitle\treference-year\tnumwords\ttime-slot\n"
        "D1\tI1\tA\tT\t1880\t10\tT3\n"
        "D1\tI2\tB\tU\t1890\t10\tT3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="duplicati"):
        read_metadata(paths, CorpusExpectations(documents=None))
