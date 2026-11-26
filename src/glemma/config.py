from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

LOG = logging.getLogger("glemma")

SPACY_MODEL = "it_core_news_lg"
STANZA_LANG = "it"
STANZA_PROCESSORS = "tokenize,pos,lemma"

EXPECTED_DOCUMENTS = 70
EXPECTED_CHARACTERS = 33_142_275
EXPECTED_WORDS = 5_486_084

SAMPLE_SIZE = 6
SAMPLE_CHARS = 2000
CONTEXT_WINDOW = 7
ORIGINAL_CONTEXT_CHARS = 180
REVIEW_RANDOM_STATE = 42
REVIEW_PER_GROUP = 2
REVIEW_MAX_CASES = 30
PREPOSITION_SAMPLE_PER_TITLE = 5
OUTSIDE_BODY_MIN_WORDS = 500

ANALYSIS_VERSION = "1"
CHECKPOINT_SCHEMA = 2

REFERENCE_SAMPLE_TITLES = (
    "Damiano, storia di una famiglia povera",
    "Cantoni il volontario",
    "Il bacio d'una morta",
    "La testa della vipera",
    "Il mio Carso",
    "Uno, nessuno e centomila",
)

REFERENCE_WORD_DIFF = {"median_abs_pct": 1.611, "mean_abs_pct": 2.5108, "max_abs_pct": 24.3952}

REFERENCE_SAMPLE = {
    "pos_agreement_pct": 94.28,
    "lemma_exact_agreement_pct": 92.44,
    "lemma_casefold_agreement_pct": 93.34,
    "unaligned_groups": 139,
}

REFERENCE_REVIEW = {
    "stanza_correct": 18,
    "spacy_correct": 7,
    "policy_dependent": 2,
    "both_wrong": 2,
    "out_of_scope_foreign_language": 1,
}

REFERENCE_HARMONIZATION = {
    "raw_spacy_total": 2006,
    "raw_stanza_total": 2129,
    "raw_total_difference": 123,
    "harmonized_spacy_total": 2006,
    "harmonized_stanza_total": 2027,
    "harmonized_total_difference": 21,
    "before_spearman": 0.4608,
    "after_spearman": 0.5975,
    "before_js": 0.3427,
    "after_js": 0.2837,
    "before_jaccard": 319 / 414,
    "after_jaccard": 629 / 693,
    "mapping_matches": 104,
    "mapping_total": 104,
}

NOTEBOOK_HARDCODED_BEFORE = {
    "Damiano, storia di una famiglia povera": (0.4496, 0.3676, 17 / 23),
    "Cantoni il volontario": (0.4791, 0.3532, 17 / 23),
    "Il bacio d'una morta": (0.5339, 0.2900, 17 / 23),
    "La testa della vipera": (0.4057, 0.3475, 17 / 23),
    "Il mio Carso": (0.3621, 0.3557, 16 / 24),
    "Uno, nessuno e centomila": (0.5344, 0.3420, 1.0),
}

PREPOSITIONS = frozenset({"di", "a", "da", "in", "su"})
ARTICLES = frozenset({"il", "lo", "la", "i", "gli", "le"})
_ARTICLE_ORDER = ("il", "lo", "la", "i", "gli", "le")
_ARTICULATED_FORMS = {
    "di": ("del", "dello", "della", "dei", "degli", "delle"),
    "a": ("al", "allo", "alla", "ai", "agli", "alle"),
    "da": ("dal", "dallo", "dalla", "dai", "dagli", "dalle"),
    "in": ("nel", "nello", "nella", "nei", "negli", "nelle"),
    "su": ("sul", "sullo", "sulla", "sui", "sugli", "sulle"),
}
SURFACE_TO_CANONICAL: dict[str, str] = {
    surface: f"{prep}+{article}"
    for prep, forms in _ARTICULATED_FORMS.items()
    for surface, article in zip(forms, _ARTICLE_ORDER)
}
SURFACE_TO_CANONICAL.update({"col": "con+il", "coi": "con+i"})
CANONICAL_TO_SURFACE: dict[str, str] = {
    canonical: surface
    for surface, canonical in SURFACE_TO_CANONICAL.items()
    if surface not in {"col", "coi"}
}
ARTICULATED_SURFACES = frozenset(SURFACE_TO_CANONICAL)
assert len(SURFACE_TO_CANONICAL) == 32 and len(CANONICAL_TO_SURFACE) == 30

TEI_BODY_XPATH = "//*[local-name()='text']/*[local-name()='body']"
METADATA_COLUMNS = ["filename", "xmlid", "author-name", "title", "reference-year", "numwords", "time-slot"]
CATALOG_COLUMNS = [
    "filename", "xmlid", "title", "author", "reference_year", "time_slot", "declared_words",
    "extracted_words", "word_difference", "word_difference_pct", "extraction_status", "error",
]


@dataclass(frozen=True)
class CorpusExpectations:
    documents: Optional[int] = EXPECTED_DOCUMENTS
    characters: Optional[int] = EXPECTED_CHARACTERS
    words: Optional[int] = EXPECTED_WORDS
    enforce_reference_sample: bool = True
    check_references: bool = True


@dataclass(frozen=True)
class Paths:
    root: Path
    output_root: Optional[Path] = None
    processed_root: Optional[Path] = None

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus_source"

    @property
    def level1_dir(self) -> Path:
        return self.corpus_dir / "level1"

    @property
    def metadata_tsv(self) -> Path:
        return self.corpus_dir / "ELTeC-ita_metadata.tsv"

    @property
    def processed_dir(self) -> Path:
        return self.processed_root if self.processed_root is not None else self.root / "data" / "processed"

    @property
    def results_dir(self) -> Path:
        return self.output_root if self.output_root is not None else self.root / "results"

    @property
    def tables_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def log_file(self) -> Path:
        return self.results_dir / "glemma.log"

    @property
    def run_metadata_json(self) -> Path:
        return self.results_dir / "run_metadata.json"

    @property
    def manifest_json(self) -> Path:
        return self.results_dir / "manifest.json"

    @property
    def catalog_csv(self) -> Path:
        return self.processed_dir / "corpus_catalog.csv"

    @property
    def texts_jsonl(self) -> Path:
        return self.processed_dir / "corpus_texts.jsonl"

    @property
    def frequencies_jsonl(self) -> Path:
        return self.processed_dir / "full_corpus_harmonized_frequencies.jsonl"

    @property
    def aggregate_csv(self) -> Path:
        return self.processed_dir / "corpus_aggregate_lemma_frequencies.csv"

    @property
    def review_full_csv(self) -> Path:
        return self.processed_dir / "lemma_divergences_manual_review.csv"

    @property
    def review_sample_csv(self) -> Path:
        return self.processed_dir / "lemma_review_sample_30.csv"

    @property
    def protected_files(self) -> tuple[Path, ...]:
        return (self.review_full_csv, self.review_sample_csv)

    def ensure_dirs(self) -> None:
        for directory in (self.processed_dir, self.tables_dir, self.figures_dir):
            directory.mkdir(parents=True, exist_ok=True)


class ValidationError(AssertionError):
    """Controllo di integrita' fallito (resiste a ``python -O``)."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def backup_file(path: Path, tag: str = "backup") -> Path:
    target = path.with_name(f"{path.stem}.{tag}_{timestamp()}{path.suffix}")
    counter = 1
    while target.exists():
        target = path.with_name(f"{path.stem}.{tag}_{timestamp()}_{counter}{path.suffix}")
        counter += 1
    shutil.copy2(path, target)
    return target


def rewrite_jsonl_atomic(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def append_jsonl_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _norm_apostrophe(value: str) -> str:
    return str(value).replace("\u2019", "'").strip()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Non serializzabile: {type(value)}")


class ReferenceChecks:
    """Confronto con i risultati scientifici di riferimento (sola verifica, nessuna alterazione dati)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.rows: list[dict[str, Any]] = []

    def check(
        self,
        name: str,
        expected: float,
        candidates: dict[str, Optional[float]],
        tol: float,
        note: str = "",
    ) -> bool:
        if not self.enabled:
            return True
        valid = {k: float(v) for k, v in candidates.items() if v is not None and not pd.isna(v)}
        matched = next((k for k, v in valid.items() if abs(v - expected) <= tol), None)
        if not valid:
            status = "NON_DISPONIBILE"
        elif matched is not None:
            status = "OK"
        else:
            status = "DIVERGENTE"
        row = {
            "check": name,
            "expected": expected,
            "tolerance": tol,
            "status": status,
            "matched_candidate": matched or "",
            "observed": "; ".join(f"{k}={v:.6g}" for k, v in valid.items()),
            "note": note,
        }
        self.rows.append(row)
        level = logging.INFO if status == "OK" else logging.WARNING
        LOG.log(level, "[riferimento] %-44s atteso=%s -> %s (%s)", name, expected, status, row["observed"])
        return status == "OK"

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


@dataclass
class Context:
    paths: Paths
    args: argparse.Namespace
    expectations: CorpusExpectations = field(default_factory=CorpusExpectations)
    checks: ReferenceChecks = field(init=False)
    outputs: list[str] = field(default_factory=list)
    stage_log: list[dict[str, Any]] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    provider: Any = None

    def __post_init__(self) -> None:
        self.checks = ReferenceChecks(enabled=self.expectations.check_references)
