from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from lxml import etree
from tqdm.auto import tqdm

from glemma.config import (
    CATALOG_COLUMNS,
    METADATA_COLUMNS,
    OUTSIDE_BODY_MIN_WORDS,
    REFERENCE_WORD_DIFF,
    TEI_BODY_XPATH,
    Context,
    CorpusExpectations,
    LOG,
    Paths,
    ValidationError,
    backup_file,
    require,
    rewrite_jsonl_atomic,
    sha256_file,
)
from glemma.reporting import _rel, write_csv


def read_metadata(paths: Paths, expectations: Optional[CorpusExpectations] = None) -> pd.DataFrame:
    exp = expectations or CorpusExpectations()
    require(paths.metadata_tsv.is_file(), f"Metadati non trovati: {paths.metadata_tsv}")
    df = pd.read_csv(paths.metadata_tsv, sep="\t", dtype=str)
    missing = [c for c in METADATA_COLUMNS if c not in df.columns]
    require(not missing, f"Colonne mancanti nei metadati: {missing}")
    require(df["filename"].notna().all(), "Metadati: filename mancanti")
    require(df["filename"].is_unique, "Metadati: filename duplicati")
    if exp.documents is not None:
        require(len(df) == exp.documents, f"Metadati: attesi {exp.documents} record, trovati {len(df)}")
    return df


def index_level1_xml(paths: Paths, filenames: Sequence[str]) -> dict[str, Path]:
    """Un solo XML per ogni record dei metadati; gli altri file di level1 sono esclusi."""
    require(paths.level1_dir.is_dir(), f"Directory XML non trovata: {paths.level1_dir}")
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(paths.level1_dir.glob("*.xml")):
        by_stem[path.stem].append(path)
    expected = set(filenames)
    missing = sorted(expected - set(by_stem))
    extra = sorted(set(by_stem) - expected)
    duplicated = sorted(k for k, v in by_stem.items() if len(v) > 1 and k in expected)
    require(not missing, f"Metadati senza XML in level1: {missing}")
    require(not duplicated, f"XML duplicati per lo stesso filename: {duplicated}")
    if extra:
        LOG.info("XML in level1 non presenti nei metadati (esclusi dall'analisi): %s", extra)
    return {name: by_stem[name][0] for name in filenames}


def tei_text_extractor(xml_path: Path) -> str:
    """Estrazione TEI: NON usare strip() sui frammenti di itertext()."""
    tree = etree.parse(str(xml_path))
    root = tree.getroot()
    body_elements = root.xpath(TEI_BODY_XPATH)
    if not body_elements:
        raise ValueError("<body> non trovato.")
    text_parts = [" ".join(body.itertext()) for body in body_elements]
    text = " ".join(text_parts)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError("Nessun testo trovato.")
    return text


def extract_single_text(filename: str, xml_path: Path) -> dict[str, Any]:
    xml_hash = sha256_file(xml_path)
    text = tei_text_extractor(xml_path)
    return {
        "filename": filename,
        "text": text,
        "characters": len(text),
        "words": len(text.split()),
        "xml_sha256": xml_hash,
        "extraction_status": "ok",
        "error": None,
    }


def extract_all_texts(xml_index: dict[str, Path]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for filename in tqdm(sorted(xml_index), desc="Estrazione TEI", unit="romanzo"):
        xml_path = xml_index[filename]
        try:
            records.append(extract_single_text(filename, xml_path))
        except Exception as exc:
            LOG.error("Estrazione fallita per %s: %s: %s", filename, type(exc).__name__, exc)
            records.append({
                "filename": filename,
                "text": None,
                "characters": 0,
                "words": 0,
                "xml_sha256": None,
                "extraction_status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return pd.DataFrame(records)


def read_texts_jsonl(path: Path) -> pd.DataFrame:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{path.name}: riga {number} non valida ({exc})") from exc
    df = pd.DataFrame(records)
    missing = {"filename", "text", "characters", "words"} - set(df.columns)
    require(not missing, f"{path.name}: campi mancanti {sorted(missing)}")
    if "xml_sha256" not in df.columns:
        df["xml_sha256"] = None
    return df[["filename", "text", "characters", "words", "xml_sha256"]]


def validate_texts(
    df: pd.DataFrame,
    expected_filenames: Sequence[str],
    expectations: Optional[CorpusExpectations] = None,
) -> None:
    exp = expectations or CorpusExpectations()
    if exp.documents is not None:
        require(len(df) == exp.documents, f"Attesi {exp.documents} documenti, trovati {len(df)}")
    require(df["filename"].is_unique, "filename duplicati nei testi")
    require(set(df["filename"]) == set(expected_filenames), "I filename dei testi non coincidono con i metadati")
    require(df["text"].notna().all(), "Testi mancanti")
    require(bool((df["text"].str.strip() != "").all()), "Testi vuoti")
    require(bool((df["text"].str.len() == df["characters"]).all()), "'characters' incoerente con il testo")
    require(bool((df["text"].str.split().str.len() == df["words"]).all()), "'words' incoerente con il testo")
    if exp.characters is not None:
        require(
            int(df["characters"].sum()) == exp.characters,
            f"Caratteri totali {int(df['characters'].sum()):,} != {exp.characters:,}",
        )
    if exp.words is not None:
        require(
            int(df["words"].sum()) == exp.words,
            f"Parole totali {int(df['words'].sum()):,} != {exp.words:,}",
        )


def load_or_extract_texts(
    paths: Paths,
    expected_filenames: Sequence[str],
    xml_index: Optional[dict[str, Path]],
    force: bool,
    expectations: Optional[CorpusExpectations] = None,
) -> tuple[pd.DataFrame, str]:
    """Carica corpus_texts.jsonl previa verifica di integrita' con gli XML sorgenti; altrimenti rigenera."""
    existing: Optional[pd.DataFrame] = None
    if paths.texts_jsonl.exists():
        try:
            existing = read_texts_jsonl(paths.texts_jsonl)
            validate_texts(existing, expected_filenames, expectations)
        except (ValidationError, ValueError, KeyError) as exc:
            LOG.warning("corpus_texts.jsonl non valido (%s): cache ignorata", exc)
            existing = None

    if xml_index is None:
        if existing is not None:
            LOG.warning(
                "XML originali di level1 non disponibili: verifica di integrita' di corpus_texts.jsonl "
                "rispetto ai file XML non eseguibile. Si procede con la cache esistente verificata internamente."
            )
            return existing, "jsonl (xml non disponibili)"
        raise FileNotFoundError(
            "Impossibile rigenerare i testi: XML di level1 non disponibili e cache assente o non valida"
        )

    current_xml_hashes = {fn: sha256_file(xml_index[fn]) for fn in expected_filenames}

    if existing is not None and not force:
        existing_hashes = dict(zip(existing["filename"], existing["xml_sha256"]))
        mismatched = [
            fn for fn in expected_filenames
            if existing_hashes.get(fn) is None or existing_hashes.get(fn) != current_xml_hashes[fn]
        ]
        if not mismatched:
            LOG.info(
                "corpus_texts.jsonl verificato rispetto agli XML originali (tutti i %d hash SHA-256 coincidono).",
                len(expected_filenames),
            )
            return existing, "jsonl+xml_verified"

        if all(existing_hashes.get(fn) is None for fn in expected_filenames):
            LOG.warning("corpus_texts.jsonl legacy privo di hash XML: verifica e ri-estrazione per aggiornare la cache...")
        else:
            LOG.warning(
                "Hash XML non coincidenti o assenti per %d documenti: %s. Ri-estrazione...",
                len(mismatched),
                mismatched,
            )

        updated_dict = existing.set_index("filename").to_dict(orient="index")
        text_changed = False
        for fn in mismatched:
            rec = extract_single_text(fn, xml_index[fn])
            if updated_dict[fn].get("text") != rec["text"]:
                text_changed = True
            updated_dict[fn]["text"] = rec["text"]
            updated_dict[fn]["characters"] = rec["characters"]
            updated_dict[fn]["words"] = rec["words"]
            updated_dict[fn]["xml_sha256"] = rec["xml_sha256"]

        texts = pd.DataFrame([{"filename": fn, **updated_dict[fn]} for fn in expected_filenames])
        validate_texts(texts, expected_filenames, expectations)

        if text_changed:
            LOG.warning("Il testo estratto dagli XML differisce dalla cache precedente: creo copia di backup.")
            backup_file(paths.texts_jsonl, "backup")
        else:
            LOG.info("I testi estratti dagli XML coincidono con la cache: aggiorno gli hash XML nel file JSONL.")

        rewrite_jsonl_atomic(paths.texts_jsonl, texts.to_dict(orient="records"))
        LOG.info("Aggiornato %s", paths.texts_jsonl.name)
        return texts, "jsonl+xml_updated"

    extracted = extract_all_texts(xml_index)
    failed = extracted[extracted["extraction_status"] != "ok"]
    require(failed.empty, f"Estrazioni fallite: {failed['filename'].tolist()}")
    texts = extracted[["filename", "text", "characters", "words", "xml_sha256"]].copy()
    validate_texts(texts, expected_filenames, expectations)

    if existing is not None:
        same_text = existing.set_index("filename")["text"].to_dict() == texts.set_index("filename")["text"].to_dict()
        same_hash = (
            existing.set_index("filename")["xml_sha256"].to_dict()
            == texts.set_index("filename")["xml_sha256"].to_dict()
        )
        if same_text and same_hash:
            LOG.info("Ri-estrazione identica a corpus_texts.jsonl (testi e hash): nessuna riscrittura necessaria.")
            return existing, "jsonl+xml_verified"
        if same_text:
            LOG.info("Ri-estrazione identica a corpus_texts.jsonl: aggiorno hash XML nel file.")
            rewrite_jsonl_atomic(paths.texts_jsonl, texts.to_dict(orient="records"))
            return texts, "jsonl+xml_verified"
        LOG.error("La ri-estrazione DIFFERISCE da corpus_texts.jsonl: file sostituito (copia di backup creata)")

    if paths.texts_jsonl.exists():
        LOG.info("Backup di %s -> %s", paths.texts_jsonl.name, backup_file(paths.texts_jsonl, "backup").name)
    rewrite_jsonl_atomic(paths.texts_jsonl, texts.to_dict(orient="records"))
    LOG.info("Scritto %s", paths.texts_jsonl.name)
    return texts, "xml"


def build_catalog(metadata: pd.DataFrame, texts: pd.DataFrame) -> pd.DataFrame:
    words = texts.set_index("filename")["words"]
    catalog = pd.DataFrame({
        "filename": metadata["filename"],
        "xmlid": metadata["xmlid"],
        "title": metadata["title"],
        "author": metadata["author-name"],
        "reference_year": metadata["reference-year"],
        "time_slot": metadata["time-slot"],
        "declared_words": pd.to_numeric(metadata["numwords"], errors="coerce"),
        "extracted_words": metadata["filename"].map(words).astype(float),
    })
    catalog["word_difference"] = catalog["extracted_words"] - catalog["declared_words"]
    catalog["word_difference_pct"] = catalog["word_difference"] / catalog["declared_words"] * 100
    catalog["extraction_status"] = "ok"
    catalog["error"] = None
    return catalog[CATALOG_COLUMNS].reset_index(drop=True)


def ensure_catalog(
    paths: Paths,
    metadata: pd.DataFrame,
    texts: pd.DataFrame,
    ctx: Optional[Context] = None,
) -> pd.DataFrame:
    """Riusa il catalogo esistente solo se coerente con testi e metadati; altrimenti backup + rigenerazione."""
    if paths.catalog_csv.exists():
        try:
            current = pd.read_csv(paths.catalog_csv, dtype=str)
            require(list(current.columns) == CATALOG_COLUMNS, "colonne del catalogo diverse dallo schema")
            require(
                current["filename"].is_unique and set(current["filename"]) == set(metadata["filename"]),
                "filename del catalogo diversi dai metadati",
            )
            require(bool((current["extraction_status"] == "ok").all()), "catalogo con estrazioni non riuscite")
            extracted = pd.to_numeric(current["extracted_words"]).astype(int).to_numpy()
            reference = texts.set_index("filename")["words"].reindex(current["filename"]).to_numpy()
            require(bool((extracted == reference).all()), "extracted_words del catalogo != parole dei testi correnti")
            declared = pd.to_numeric(current["declared_words"]).to_numpy()
            declared_ref = pd.to_numeric(
                metadata.set_index("filename")["numwords"].reindex(current["filename"])
            ).to_numpy()
            require(bool(np.array_equal(declared, declared_ref)), "declared_words del catalogo != metadati")
            LOG.info("corpus_catalog.csv coerente con i testi correnti: riutilizzato")
            if ctx is not None:
                ctx.outputs.append(str(_rel(paths.catalog_csv, ctx)))
            return current
        except (ValidationError, ValueError, KeyError) as exc:
            LOG.warning(
                "corpus_catalog.csv non coerente (%s): backup %s e rigenerazione",
                exc,
                backup_file(paths.catalog_csv, "backup").name,
            )
    catalog = build_catalog(metadata, texts)
    write_csv(catalog, paths.catalog_csv, ctx)
    return catalog.astype(str).replace({"nan": "", "None": ""})


def build_corpus_df(texts: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    meta = catalog[["filename", "title", "reference_year", "author", "time_slot"]]
    corpus = meta.merge(texts, on="filename", how="left", validate="one_to_one")
    corpus["reference_year"] = pd.to_numeric(corpus["reference_year"], errors="raise").astype(int)
    return corpus


def run_mandatory_checks(
    corpus_texts_df: pd.DataFrame,
    expectations: Optional[CorpusExpectations] = None,
) -> None:
    exp = expectations or CorpusExpectations()
    if exp.documents is not None:
        require(len(corpus_texts_df) == exp.documents, "documenti != atteso")
    require(bool(corpus_texts_df["text"].notna().all()), "testi mancanti")
    if exp.characters is not None:
        require(int(corpus_texts_df["characters"].sum()) == exp.characters, "caratteri totali != atteso")
    if exp.words is not None:
        require(int(corpus_texts_df["words"].sum()) == exp.words, "parole totali != atteso")
    require(bool(corpus_texts_df["title"].notna().all()), "titoli mancanti dopo il merge")
    require(bool(corpus_texts_df["reference_year"].notna().all()), "anni mancanti dopo il merge")
    require(corpus_texts_df["filename"].is_unique, "filename duplicati")


def _inspect_xml_sections(xml_path: Path) -> dict[str, int]:
    root = etree.parse(str(xml_path)).getroot()
    counts: dict[str, int] = {}
    for text_element in root.xpath("//*[local-name()='text']"):
        for child in text_element:
            if not isinstance(child.tag, str):
                continue
            name = etree.QName(child).localname
            counts[name] = counts.get(name, 0) + len(" ".join(child.itertext()).split())
    return counts


def _inspect_xml_detail(xml_path: Path, preview_chars: int = 300) -> dict[str, Any]:
    root = etree.parse(str(xml_path)).getroot()
    everything = Counter(etree.QName(e).localname for e in root.iter() if isinstance(e.tag, str))
    bodies = root.xpath(TEI_BODY_XPATH)
    inside = Counter(etree.QName(e).localname for e in bodies[0].iter() if isinstance(e.tag, str)) if bodies else Counter()
    body_words = len(" ".join(bodies[0].itertext()).split()) if bodies else 0
    full_words = len(" ".join(root.itertext()).split())
    header = root.xpath("//*[local-name()='teiHeader']")
    header_words = len(" ".join(header[0].itertext()).split()) if header else 0

    sections: dict[str, list[dict[str, Any]]] = {}
    for section in ("front", "back"):
        rows = []
        for index, node in enumerate(root.xpath(f"//*[local-name()='text']/*[local-name()='{section}']"), start=1):
            text = re.sub(r"\s+", " ", " ".join(node.itertext())).strip()
            elements = Counter(etree.QName(e).localname for e in node.iter() if isinstance(e.tag, str))
            rows.append({
                "section": section,
                "index": index,
                "words": len(text.split()),
                "tei_elements": json.dumps(dict(elements), ensure_ascii=False),
                "preview": text[:preview_chars],
            })
        sections[section] = rows

    return {
        "everything": everything,
        "inside": inside,
        "has_body": bool(bodies),
        "word_counts": {
            "body_words": body_words,
            "full_words": full_words,
            "header_words": header_words,
            "outside_body_words": full_words - body_words,
        },
        "sections": sections,
    }


def count_text_sections(xml_path: Path) -> dict[str, int]:
    return _inspect_xml_sections(xml_path)


def tei_element_counts(xml_path: Path) -> tuple[Counter, Counter]:
    detail = _inspect_xml_detail(xml_path)
    return detail["everything"], detail["inside"]


def tei_word_counts(xml_path: Path) -> dict[str, int]:
    detail = _inspect_xml_detail(xml_path)
    require(detail["has_body"], f"Nessun body in {xml_path.name}")
    return detail["word_counts"]


def section_structure(xml_path: Path, section: str, preview_chars: int = 300) -> list[dict[str, Any]]:
    return _inspect_xml_detail(xml_path, preview_chars=preview_chars)["sections"].get(section, [])


def extraction_diagnostics(ctx: Context) -> None:
    paths: Paths = ctx.paths
    corpus: pd.DataFrame = ctx.data["corpus_df"]
    catalog = ctx.data["catalog_df"].copy()
    xml_index: Optional[dict[str, Path]] = ctx.data.get("xml_index")

    size = pd.DataFrame({"characters": corpus["characters"].describe(), "words": corpus["words"].describe()})
    size.loc["sum"] = [corpus["characters"].sum(), corpus["words"].sum()]
    write_csv(
        size.reset_index().rename(columns={"index": "statistic"}),
        paths.tables_dir / "corpus_size_summary.csv",
        ctx,
    )

    cat = catalog.copy()
    for col in ("declared_words", "extracted_words"):
        cat[col] = pd.to_numeric(cat[col], errors="coerce")
    cat["word_difference_pct"] = (cat["extracted_words"] - cat["declared_words"]) / cat["declared_words"] * 100
    cat["abs_difference_pct"] = cat["word_difference_pct"].abs()
    summary = pd.DataFrame([{
        "documents": len(cat),
        "median_abs_pct": cat["abs_difference_pct"].median(),
        "mean_abs_pct": cat["abs_difference_pct"].mean(),
        "max_abs_pct": cat["abs_difference_pct"].max(),
        "n_extracted_gt_declared": int((cat["word_difference_pct"] > 0).sum()),
        "n_extracted_lt_declared": int((cat["word_difference_pct"] < 0).sum()),
    }])
    write_csv(summary, paths.tables_dir / "extraction_word_difference_summary.csv", ctx)
    for key, expected in REFERENCE_WORD_DIFF.items():
        ctx.checks.check(
            f"extraction.{key}",
            expected,
            {"observed": float(summary.loc[0, key])},
            0.001,
            "mediana < media => outlier da front/back matter",
        )
    outliers = cat.sort_values("abs_difference_pct", ascending=False, kind="stable")
    write_csv(
        outliers[
            ["filename", "xmlid", "title", "declared_words", "extracted_words", "word_difference_pct", "abs_difference_pct"]
        ],
        paths.tables_dir / "extraction_outliers.csv",
        ctx,
    )

    if not xml_index:
        LOG.warning("XML non disponibili: salto conteggi per sezione TEI")
        return

    rows = []
    for row in tqdm(cat.itertuples(), total=len(cat), desc="Sezioni TEI", unit="romanzo", leave=False):
        rows.append({
            "filename": row.filename,
            "title": row.title,
            "declared_words": row.declared_words,
            **_inspect_xml_sections(xml_index[row.filename]),
        })
    sections = pd.DataFrame(rows).fillna(0)
    for col in ("front", "body", "back"):
        if col not in sections:
            sections[col] = 0
    sections["outside_body_words"] = sections["front"] + sections["back"]
    sections["outside_body_pct"] = sections["outside_body_words"] / sections["declared_words"] * 100
    write_csv(sections, paths.tables_dir / "section_word_counts.csv", ctx)

    # Cache dettagliata per i soli documenti ispezionati (evita parse multipli dello stesso XML)
    detail_cache: dict[str, dict[str, Any]] = {}

    def get_detail(fn: str) -> dict[str, Any]:
        if fn not in detail_cache:
            detail_cache[fn] = _inspect_xml_detail(xml_index[fn])
        return detail_cache[fn]

    elem_rows = []
    for row in outliers.head(5).itertuples():
        det = get_detail(row.filename)
        for scope, counter in (("document", det["everything"]), ("body", det["inside"])):
            for name, count in counter.most_common(15):
                elem_rows.append({"filename": row.filename, "scope": scope, "element": name, "count": count})
    write_csv(pd.DataFrame(elem_rows), paths.tables_dir / "extraction_outliers_tei_elements.csv", ctx)

    neg_rows = []
    for row in outliers[outliers["word_difference_pct"] < 0].head(4).itertuples():
        det = get_detail(row.filename)
        require(det["has_body"], f"Nessun body in {row.filename}")
        neg_rows.append({
            "filename": row.filename,
            "title": row.title,
            "declared_words": row.declared_words,
            **det["word_counts"],
        })
    write_csv(pd.DataFrame(neg_rows), paths.tables_dir / "negative_outliers_word_counts.csv", ctx)

    big = sections[sections["outside_body_words"] >= OUTSIDE_BODY_MIN_WORDS].sort_values(
        "outside_body_words", ascending=False
    )
    struct_rows = []
    for row in big.itertuples():
        det = get_detail(row.filename)
        for section in ("front", "back"):
            if getattr(row, section, 0) > 0:
                for item in det["sections"][section]:
                    struct_rows.append({"filename": row.filename, "title": row.title, **item})
    write_csv(
        pd.DataFrame(
            struct_rows,
            columns=["filename", "title", "section", "index", "words", "tei_elements", "preview"],
        ),
        paths.tables_dir / "front_back_structure.csv",
        ctx,
    )
