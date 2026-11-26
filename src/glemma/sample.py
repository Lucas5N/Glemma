from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from glemma.config import (
    CONTEXT_WINDOW,
    ORIGINAL_CONTEXT_CHARS,
    REFERENCE_SAMPLE_TITLES,
    REVIEW_MAX_CASES,
    REVIEW_PER_GROUP,
    REVIEW_RANDOM_STATE,
    SAMPLE_CHARS,
    SAMPLE_SIZE,
    Context,
    CorpusExpectations,
    LOG,
    _norm_apostrophe,
    require,
)
from glemma.nlp import Tok, annotate_spacy, annotate_stanza
from glemma.reporting import _rel


@dataclass
class SampleDoc:
    filename: str
    title: str
    author: str
    reference_year: int
    time_slot: str
    text: str
    spacy: list[Tok]
    stanza: list[Tok]


def select_sample_documents(
    corpus: pd.DataFrame,
    first_filename: str,
    expectations: Optional[CorpusExpectations] = None,
) -> pd.DataFrame:
    exp = expectations or CorpusExpectations()
    pool = corpus.copy()
    pool["reference_year"] = pd.to_numeric(pool["reference_year"], errors="coerce")
    pool = pool.dropna(subset=["reference_year", "text"])
    pool = pool[pool["filename"] != first_filename]

    if exp.enforce_reference_sample:
        wanted = {_norm_apostrophe(t) for t in REFERENCE_SAMPLE_TITLES}
        chosen = pool[pool["title"].map(_norm_apostrophe).isin(wanted)]
        require(len(chosen) == SAMPLE_SIZE, f"Titoli di riferimento non trovati nel corpus (trovati {len(chosen)})")
        return chosen.sort_values("reference_year", kind="stable").reset_index(drop=True)

    pool = pool.sort_values("reference_year", kind="stable").reset_index(drop=True)
    n_pick = min(SAMPLE_SIZE, len(pool))
    if n_pick == 0:
        return pool.head(0)
    indices = np.linspace(0, len(pool) - 1, n_pick).round().astype(int)
    return pool.iloc[indices].drop_duplicates(subset="filename").reset_index(drop=True)


def build_sample(ctx: Context) -> tuple[list[SampleDoc], Optional[SampleDoc]]:
    corpus: pd.DataFrame = ctx.data["corpus_df"]
    first = str(ctx.data["catalog_df"].iloc[0]["filename"])
    sample_df = select_sample_documents(corpus, first, ctx.expectations)
    models = ctx.provider.get()

    def make(row: Any) -> SampleDoc:
        text = row.text[:SAMPLE_CHARS]
        if ctx.expectations.enforce_reference_sample:
            require(len(text) == SAMPLE_CHARS, f"{row.filename}: estratto < {SAMPLE_CHARS} caratteri")
        return SampleDoc(
            row.filename,
            row.title,
            row.author,
            int(row.reference_year),
            row.time_slot,
            text,
            annotate_spacy(models.spacy_nlp, text),
            annotate_stanza(models.stanza_nlp, text),
        )

    docs = [make(row) for row in tqdm(list(sample_df.itertuples()), desc="Annotazione campione", unit="doc", leave=False)]
    pilot_rows = list(corpus[corpus["filename"] == first].itertuples())
    return docs, (make(pilot_rows[0]) if pilot_rows else None)


def align_tokens(spacy_toks: Sequence[Tok], stanza_toks: Sequence[Tok]) -> tuple[list[dict], list[dict]]:
    matcher = SequenceMatcher(None, [t.surface for t in spacy_toks], [t.surface for t in stanza_toks], autojunk=False)
    aligned: list[dict] = []
    unaligned: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                sp, st = spacy_toks[i], stanza_toks[j]
                aligned.append({
                    "token": sp.surface,
                    "spacy_pos": sp.pos,
                    "stanza_pos": st.pos,
                    "spacy_lemma": sp.lemma,
                    "stanza_lemma": st.lemma,
                    "spacy_index": i,
                    "stanza_index": j,
                })
        else:
            unaligned.append({
                "operation": tag,
                "spacy": [t.surface for t in spacy_toks[i1:i2]],
                "stanza": [t.surface for t in stanza_toks[j1:j2]],
                "spacy_indices": (i1, i2),
                "stanza_indices": (j1, j2),
            })
    return aligned, unaligned


COMPARISON_COLUMNS = ["token", "spacy_pos", "stanza_pos", "spacy_lemma", "stanza_lemma", "spacy_index", "stanza_index"]


def comparison_frame(aligned: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(aligned, columns=COMPARISON_COLUMNS)
    if df.empty:
        for col in ("pos_agreement", "lemma_agreement", "lemma_casefold_agreement"):
            df[col] = pd.Series(dtype=bool)
        return df
    df["pos_agreement"] = df["spacy_pos"] == df["stanza_pos"]
    df["lemma_agreement"] = df["spacy_lemma"] == df["stanza_lemma"]
    df["lemma_casefold_agreement"] = (
        df["spacy_lemma"].fillna("").str.casefold() == df["stanza_lemma"].fillna("").str.casefold()
    )
    return df


def compare_models(spacy_toks: Sequence[Tok], stanza_toks: Sequence[Tok]) -> tuple[dict, pd.DataFrame, list[dict]]:
    aligned, unaligned = align_tokens(spacy_toks, stanza_toks)
    comparison = comparison_frame(aligned)
    nan = float("nan")
    has = not comparison.empty
    metrics = {
        "spacy_tokens": len(spacy_toks),
        "stanza_tokens": len(stanza_toks),
        "aligned_tokens": len(comparison),
        "unaligned_groups": len(unaligned),
        "pos_agreement": comparison["pos_agreement"].mean() if has else nan,
        "lemma_agreement": comparison["lemma_agreement"].mean() if has else nan,
        "lemma_casefold_agreement": comparison["lemma_casefold_agreement"].mean() if has else nan,
        "pos_disagreements": int((~comparison["pos_agreement"]).sum()),
        "lemma_disagreements": int((~comparison["lemma_agreement"]).sum()),
    }
    return metrics, comparison, unaligned


@dataclass
class SampleComparison:
    by_document: pd.DataFrame
    comparisons: dict[str, pd.DataFrame]
    unaligned: dict[str, list[dict]]
    all_aligned: pd.DataFrame
    tokenization: pd.DataFrame
    aggregate: pd.DataFrame


def compare_sample(docs: Sequence[SampleDoc]) -> SampleComparison:
    results, comparisons, unaligned_by_doc = [], {}, {}
    for doc in docs:
        metrics, comparison, unaligned = compare_models(doc.spacy, doc.stanza)
        results.append({
            "filename": doc.filename,
            "title": doc.title,
            "author": doc.author,
            "reference_year": doc.reference_year,
            "time_slot": doc.time_slot,
            "characters": len(doc.text),
            **metrics,
        })
        comparisons[doc.filename] = comparison
        unaligned_by_doc[doc.filename] = unaligned
    by_document = pd.DataFrame(results)

    pieces = []
    for doc in docs:
        piece = comparisons[doc.filename].copy()
        piece.insert(0, "reference_year", doc.reference_year)
        piece.insert(0, "title", doc.title)
        piece.insert(0, "filename", doc.filename)
        pieces.append(piece)
    all_aligned = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        columns=["filename", "title", "reference_year"] + COMPARISON_COLUMNS
        + ["pos_agreement", "lemma_agreement", "lemma_casefold_agreement"]
    )

    tok_rows = []
    for doc in docs:
        for item in unaligned_by_doc[doc.filename]:
            tok_rows.append({
                "title": doc.title,
                "reference_year": doc.reference_year,
                "operation": item["operation"],
                "spacy_tokens": " ".join(item["spacy"]),
                "stanza_tokens": " ".join(item["stanza"]),
                "spacy_token_count": len(item["spacy"]),
                "stanza_token_count": len(item["stanza"]),
            })
    tokenization = pd.DataFrame(
        tok_rows,
        columns=[
            "title", "reference_year", "operation", "spacy_tokens", "stanza_tokens",
            "spacy_token_count", "stanza_token_count",
        ],
    )

    agg_rows = []
    for column, label in (
        ("pos_agreement", "pos"),
        ("lemma_agreement", "lemma_exact"),
        ("lemma_casefold_agreement", "lemma_casefold"),
    ):
        agg_rows.append({
            "metric": label,
            "micro_pct": all_aligned[column].mean() * 100 if len(all_aligned) else float("nan"),
            "macro_pct": by_document[column].mean() * 100 if len(by_document) else float("nan"),
            "aligned_tokens": len(all_aligned),
            "note": "accordo tra modelli, NON accuracy rispetto a un gold standard",
        })
    return SampleComparison(by_document, comparisons, unaligned_by_doc, all_aligned, tokenization, pd.DataFrame(agg_rows))


def classify_aligned(all_aligned: pd.DataFrame) -> pd.DataFrame:
    df = all_aligned.copy()
    df["pos_disagreement"] = df["spacy_pos"] != df["stanza_pos"]
    df["lemma_disagreement"] = df["spacy_lemma"] != df["stanza_lemma"]
    df["lemma_casefold_disagreement"] = (
        df["spacy_lemma"].fillna("").str.casefold() != df["stanza_lemma"].fillna("").str.casefold()
    )
    df["case_only"] = df["lemma_disagreement"] & ~df["lemma_casefold_disagreement"]
    df["substantive_lemma_difference"] = df["lemma_casefold_disagreement"]
    return df


def build_context_df(docs: Sequence[SampleDoc], comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns = [
        "filename", "title", "reference_year", "token", "spacy_pos", "stanza_pos",
        "spacy_lemma", "stanza_lemma", "spacy_context", "stanza_context",
    ]
    records = []
    for doc in docs:
        comp = comparisons[doc.filename]
        if comp.empty:
            continue
        for row in comp[~comp["lemma_casefold_agreement"]].itertuples():
            i, j = row.spacy_index, row.stanza_index
            sp_ctx = doc.spacy[max(0, i - CONTEXT_WINDOW):min(len(doc.spacy), i + CONTEXT_WINDOW + 1)]
            st_ctx = doc.stanza[max(0, j - CONTEXT_WINDOW):min(len(doc.stanza), j + CONTEXT_WINDOW + 1)]
            records.append({
                "filename": doc.filename,
                "title": doc.title,
                "reference_year": doc.reference_year,
                "token": row.token,
                "spacy_pos": row.spacy_pos,
                "stanza_pos": row.stanza_pos,
                "spacy_lemma": row.spacy_lemma,
                "stanza_lemma": row.stanza_lemma,
                "spacy_context": " ".join(t.surface for t in sp_ctx),
                "stanza_context": " ".join(t.surface for t in st_ctx),
            })
    return pd.DataFrame(records, columns=columns)


SUSPICIOUS_TOKENS = {"abbaja", "affideresti", "dirò", "soglia", "vestiva", "abbellì"}


def classify_divergence(row: Any) -> str:
    token = str(row["token"]).casefold()
    spacy_lemma = str(row["spacy_lemma"]).casefold()
    stanza_lemma = str(row["stanza_lemma"]).casefold()
    if token in SUSPICIOUS_TOKENS:
        return "possible_model_error"
    if row["spacy_pos"] != row["stanza_pos"]:
        return "pos_ambiguity"
    if token.endswith(("ar", "er", "ir")) and (spacy_lemma == token or stanza_lemma == token):
        return "apocope"
    if token.endswith(("ò", "à", "erò", "erà")):
        return "verbal_inflection"
    return "other"


def pilot_summary(pilot: SampleDoc) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, comparison, _ = compare_models(pilot.spacy, pilot.stanza)
    exact = comparison["lemma_agreement"] if not comparison.empty else pd.Series(dtype=bool)
    fold = comparison["lemma_casefold_agreement"] if not comparison.empty else pd.Series(dtype=bool)
    sp_lemmas = {t.lemma.lower() for t in pilot.spacy if not t.is_punct}
    st_lemmas = {t.lemma.lower() for t in pilot.stanza if t.pos != "PUNCT"}
    summary = {
        "filename": pilot.filename,
        "title": pilot.title,
        **metrics,
        "case_only_differences": int((~exact & fold).sum()) if len(exact) else 0,
        "spacy_distinct_lemmas": len(sp_lemmas),
        "stanza_distinct_lemmas": len(st_lemmas),
        "stanza_X_tokens": sum(t.pos == "X" for t in pilot.stanza),
        "stanza_words_without_offsets": sum(t.start is None or t.end is None for t in pilot.stanza),
        "note": "pilot: token spaCy senza spazi; non incluso nei 6 romanzi del campione",
    }
    spacy_pos, stanza_pos = Counter(t.pos for t in pilot.spacy), Counter(t.pos for t in pilot.stanza)
    pos_rows = [
        {"pos": pos, "spacy": spacy_pos.get(pos, 0), "stanza": stanza_pos.get(pos, 0)}
        for pos in sorted(set(spacy_pos) | set(stanza_pos))
    ]
    return pd.DataFrame([summary]), pd.DataFrame(pos_rows)


REVIEW_COLUMNS = [
    "title", "reference_year", "token", "spacy_context", "spacy_pos", "stanza_pos",
    "spacy_lemma", "stanza_lemma", "expected_pos", "expected_lemma", "divergence_type",
    "review_status", "notes",
]
ALIGNMENT_CANDIDATES = {"n'", "vrai", "personne", "l'", "m'", "m’", "d'", "D'"}

PRELIMINARY_FULL = {
    "ortaglie": ("ortaglia", "stanza_correct", "Normalizzazione del plurale."),
    "soglia": ("solere", "both_wrong", "Uso arcaico del verbo solere."),
    "frugar": ("frugare", "stanza_correct", "Apocope dell'infinito."),
    "andrò": ("andare", "stanza_correct", "Lemma verbale."),
    "antiquarii": ("antiquario", "stanza_correct", "Normalizzazione della grafia storica."),
    "storpiarono": ("storpiare", "stanza_correct", "SpaCy assegna anche un POS errato."),
    "danno": ("dare", "stanza_correct", "Forma verbale."),
    "dirò": ("dire", "stanza_correct", "Lemma verbale."),
    "dabben": ("dabbene", "spacy_correct", "Aggettivo arcaico."),
    "piacciono": ("piacere", "stanza_correct", "Lemma verbale."),
    "velite": ("velite", "spacy_correct", "Sostantivo storico."),
    "avanzo": ("avanzo", "spacy_correct", "Sostantivo nel contesto."),
    "abbandonato": ("abbandonato", "spacy_correct", "Participio con funzione aggettivale."),
    "candide": ("candido", "spacy_correct", "Aggettivo femminile plurale."),
    "vestiva": ("vestire", "stanza_correct", "Forma verbale."),
    "invocar": ("invocare", "stanza_correct", "Apocope dell'infinito."),
    "romori": ("romore", "stanza_correct", "Plurale storico."),
    "CANTONI": ("CANTONI", "spacy_correct", "Nome proprio in un titolo."),
    "vrai": ("vrai", "stanza_correct", "Forma francese."),
    "personne": ("personne", "stanza_correct", "Forma francese."),
    "varrebbero": ("valere", "stanza_correct", "Lemma verbale."),
    "abbellì": ("abbellire", "stanza_correct", "Lemma verbale."),
    "animati": ("animato", "stanza_correct", "Participio con funzione aggettivale."),
    "affideresti": ("affidare", "both_wrong", "Entrambi i lemmi sono errati."),
}

PROPOSALS_SAMPLE = {
    "candide": ("candido", "spacy_correct", "Aggettivo femminile plurale."),
    "velite": ("velite", "spacy_correct", "Sostantivo storico."),
    "innamorato": ("innamorato", "policy_dependent", "Participio con funzione aggettivale."),
    "storpiarono": ("storpiare", "stanza_correct", "Verbo flesso; POS di spaCy sospetto."),
    "vrai": ("vrai", "stanza_correct", "Forma francese."),
    "sei": ("essere", "stanza_correct", "Forma verbale."),
    "varrebbero": ("valere", "stanza_correct", "Verbo flesso."),
    "affideresti": ("affidare", "both_wrong", "Entrambi i lemmi sono errati."),
    "amareggiasse": ("amareggiare", "stanza_correct", "Verbo flesso."),
    "Essi": ("esso", "spacy_correct", "Lemma pronominale convenzionale."),
    "freschissima": ("fresco", "stanza_correct", "Superlativo assoluto."),
    "vestiva": ("vestire", "stanza_correct", "Forma verbale."),
    "accaniti": ("accanito", "stanza_correct", "Aggettivo plurale."),
    "corrugò": ("corrugare", "stanza_correct", "Verbo flesso."),
    "aperti": ("aperto", "stanza_correct", "Aggettivo plurale."),
    "dirvi": ("dire", "both_wrong", "Lemma verbale e clitico non separati correttamente."),
    "col": ("con il", "spacy_correct", "Preposizione articolata."),
    "piove": ("piovere", "stanza_correct", "Forma verbale impersonale."),
    "risposi": ("rispondere", "stanza_correct", "Verbo flesso."),
}

UPDATES_SAMPLE = {
    ("innamorato", "Damiano, storia di una famiglia povera"): (
        "innamorato", "policy_dependent", "Participio con funzione aggettivale; dipende dalla convenzione."
    ),
    ("cogli", "Il bacio d'una morta"): (
        "con gli", "spacy_correct", "Nel contesto 'uscirono cogli altri': preposizione articolata."
    ),
    ("voltò", "La testa della vipera"): ("voltare", "spacy_correct", "Nel contesto 'si voltò bruscamente'."),
    ("seduto", "La testa della vipera"): (
        "seduto", "policy_dependent", "Participio con funzione aggettivale nella costruzione 'da seduto'."
    ),
    ("D'", "Il mio Carso"): ("di", "spacy_correct", "Nel contesto 'D'inverno': preposizione di."),
    ("col", "Il mio Carso"): ("con il", "spacy_correct", "Nel contesto 'col tetto di paglia'."),
    ("ché", "Uno, nessuno e centomila"): ("poiché", "stanza_correct", "Congiunzione causale."),
    ("Mia", "Uno, nessuno e centomila"): ("mio", "stanza_correct", "Aggettivo possessivo nel titolo del capitolo."),
    ("le", "Uno, nessuno e centomila"): ("le", "stanza_correct", "Pronome personale indiretto in 'le risposi'."),
}


def find_token_context(text: str, token: str, window: int = ORIGINAL_CONTEXT_CHARS) -> list[str]:
    if not isinstance(text, str) or not token:
        return []
    pattern = re.compile(r"(?<!\w)" + re.escape(token) + r"(?!\w)", flags=re.IGNORECASE)
    return [
        text[max(0, m.start() - window):min(len(text), m.end() + window)].replace("\n", " ")
        for m in pattern.finditer(text)
    ]


def _apply_annotation(df: pd.DataFrame, mask: pd.Series, lemma: str, judgment: str, note: str) -> None:
    df.loc[mask, "expected_lemma"] = lemma
    df.loc[mask, "judgment"] = judgment
    df.loc[mask, "notes"] = note


def build_review_frames(context_df: pd.DataFrame, texts_by_filename: dict[str, str]) -> dict[str, pd.DataFrame]:
    review_df = context_df.copy()
    for column in ("spacy_lemma", "stanza_lemma"):
        review_df[column] = review_df[column].fillna("").astype(str)
    review_df["spacy_lemma_norm"] = review_df["spacy_lemma"].str.casefold()
    review_df["stanza_lemma_norm"] = review_df["stanza_lemma"].str.casefold()
    review_df["preliminary_category"] = review_df.apply(classify_divergence, axis=1) if len(review_df) else ""

    lemma_pairs = (
        review_df.groupby(["token", "spacy_lemma_norm", "stanza_lemma_norm", "spacy_pos", "stanza_pos"], dropna=False)
        .agg(
            occurrences=("filename", "size"),
            documents=("title", "nunique"),
            examples=("title", lambda x: "; ".join(pd.unique(x)[:3])),
        )
        .reset_index()
        .sort_values(["occurrences", "token"], ascending=[False, True], kind="stable")
    )

    manual = review_df.copy()
    manual["expected_lemma"] = ""
    manual["expected_pos"] = ""
    manual["divergence_type"] = ""
    manual["review_status"] = "da_verificare"
    manual["notes"] = ""
    manual = manual[["filename"] + REVIEW_COLUMNS]

    priority = manual.copy()
    priority["same_lemma_as_surface_spacy"] = priority["spacy_lemma"].str.casefold() == priority["token"].str.casefold()
    priority["same_lemma_as_surface_stanza"] = priority["stanza_lemma"].str.casefold() == priority["token"].str.casefold()
    priority["pos_disagreement"] = priority["spacy_pos"] != priority["stanza_pos"]
    priority["priority_score"] = (
        priority["pos_disagreement"].astype(int) * 2
        + priority["same_lemma_as_surface_spacy"].astype(int)
        + priority["same_lemma_as_surface_stanza"].astype(int)
    )
    priority = priority.sort_values(["priority_score", "reference_year"], ascending=[False, True], kind="stable")

    groups = manual.copy()
    groups["review_group"] = "lemma_only"
    groups.loc[groups["spacy_pos"] != groups["stanza_pos"], "review_group"] = "pos_and_lemma"
    groups.loc[groups["token"].isin(ALIGNMENT_CANDIDATES), "review_group"] = "alignment_or_language"
    groups["original_context"] = [
        " || ".join(find_token_context(texts_by_filename.get(fn, ""), tok)[:3])
        for fn, tok in zip(groups["filename"], groups["token"])
    ]

    full = groups.copy()
    full["expected_lemma"] = ""
    full["judgment"] = ""
    full["notes"] = ""
    for token, (lemma, judgment, note) in PRELIMINARY_FULL.items():
        _apply_annotation(full, full["token"] == token, lemma, judgment, note)

    samples = []
    for _, doc_group in groups.groupby("title"):
        for _, category_group in doc_group.groupby("review_group"):
            samples.append(
                category_group.sample(n=min(REVIEW_PER_GROUP, len(category_group)), random_state=REVIEW_RANDOM_STATE)
            )
    sample = pd.concat(samples, ignore_index=True) if samples else groups.head(0).copy()
    if len(sample) > REVIEW_MAX_CASES:
        sample = sample.sample(n=REVIEW_MAX_CASES, random_state=REVIEW_RANDOM_STATE).reset_index(drop=True)
    sample["expected_lemma"] = ""
    sample["judgment"] = ""
    sample["notes"] = ""
    sample = sample.sort_values(["reference_year", "review_group", "token"]).reset_index(drop=True)
    for token, (lemma, judgment, note) in PROPOSALS_SAMPLE.items():
        _apply_annotation(sample, sample["token"] == token, lemma, judgment, note)
    for (token, title), (lemma, judgment, note) in UPDATES_SAMPLE.items():
        _apply_annotation(sample, (sample["token"] == token) & (sample["title"] == title), lemma, judgment, note)
    for token in ("m'", "m’"):
        _apply_annotation(
            sample,
            sample["token"] == token,
            "mi",
            "stanza_correct",
            "Clitico italiano: normalizzazione della forma apostrofata a mi.",
        )
    _apply_annotation(
        sample,
        sample["token"] == "l'",
        "",
        "out_of_scope_foreign_language",
        "Articolo eliso francese in l'aumone e l'Italie; "
        "non valutabile con la convenzione di lemmatizzazione italiana.",
    )
    return {"lemma_pairs": lemma_pairs, "priority": priority, "full": full, "sample": sample}


def ensure_review_files(ctx: Context, full: pd.DataFrame, sample: pd.DataFrame) -> dict[str, str]:
    """Crea i CSV di revisione SOLO se assenti. Quelli esistenti restano intatti."""
    status = {}
    for path, frame in ((ctx.paths.review_full_csv, full), (ctx.paths.review_sample_csv, sample)):
        if path.exists():
            status[path.name] = "preservato (non modificato)"
            LOG.info("Revisione manuale %s gia' presente: NON sovrascritto", path.name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.drop(columns=["filename"], errors="ignore").to_csv(path, index=False, encoding="utf-8")
            status[path.name] = "creato (non esisteva)"
            LOG.warning("%s non esisteva: ricreato con le annotazioni del notebook", path.name)
            ctx.outputs.append(str(_rel(path, ctx)))
    return status


def summarize_manual_review(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    require("judgment" in frame.columns, f"{path.name}: colonna 'judgment' assente")
    counts = frame["judgment"].replace("", "(non giudicato)").value_counts()
    summary = counts.rename_axis("judgment").reset_index(name="count")
    summary["share_pct"] = summary["count"] / summary["count"].sum() * 100
    summary["note"] = "campione di divergenze, NON statisticamente rappresentativo dell'accuratezza generale"
    return summary
