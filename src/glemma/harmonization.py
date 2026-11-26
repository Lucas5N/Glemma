from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Optional, Sequence

import pandas as pd

from glemma.config import (
    ARTICLES,
    ARTICULATED_SURFACES,
    CANONICAL_TO_SURFACE,
    NOTEBOOK_HARDCODED_BEFORE,
    PREPOSITIONS,
    PREPOSITION_SAMPLE_PER_TITLE,
    REFERENCE_HARMONIZATION,
    REVIEW_RANDOM_STATE,
    SURFACE_TO_CANONICAL,
    Context,
    LOG,
)
from glemma.metrics import _freq_result, lemma_comparison_table, metrics_frame
from glemma.nlp import Tok
from glemma.reporting import write_csv
from glemma.sample import SampleDoc


# --- Funzioni incluse in logic_fingerprint(): mantenere AST identico per compatibilita' checkpoint ---
def normalize_lemma_punctuation(lemma: str) -> str:
    lemma = lemma.strip()
    lemma = re.sub(r"\(\d+\)$", "", lemma)         # riferimenti numerici finali: (1), (2)
    lemma = re.sub(r"^[^\w'’]+", "", lemma)        # punteggiatura iniziale (apostrofi conservati)
    lemma = re.sub(r"[^\w'’]+$", "", lemma)        # punteggiatura finale (apostrofi conservati)
    return lemma.lower()


def _add_valid_lemma(counter: Counter, lemma: Any) -> None:
    if not lemma:
        return
    lemma = normalize_lemma_punctuation(str(lemma))
    if lemma and any(char.isalpha() for char in lemma):
        counter[lemma] += 1


def corpus_spacy_counter(tokens: Sequence[Tok]) -> Counter:
    """Cella 125: forma articolata -> canonica; altrimenti lemma spaCy; poi normalizzazione della punteggiatura."""
    frequencies: Counter = Counter()
    for token in tokens:
        if token.is_punct:
            continue
        surface = token.surface.lower()
        lemma = SURFACE_TO_CANONICAL[surface] if surface in SURFACE_TO_CANONICAL else token.lemma.lower()
        _add_valid_lemma(frequencies, lemma)
    return frequencies


def corpus_stanza_counter(tokens: Sequence[Tok]) -> Counter:
    """Cella 125: ADP+DET ricomposti solo DENTRO la stessa frase (diverso dal campione, cella 102)."""
    frequencies: Counter = Counter()
    i, n = 0, len(tokens)
    while i < n:
        word = tokens[i]
        surface = word.surface.lower()
        if surface in SURFACE_TO_CANONICAL:
            _add_valid_lemma(frequencies, SURFACE_TO_CANONICAL[surface])
            i += 1
            continue
        if i + 1 < n and tokens[i + 1].sent == word.sent:
            nxt = tokens[i + 1]
            canonical = surface + "+" + nxt.surface.lower()
            if word.pos == "ADP" and nxt.pos == "DET" and canonical in CANONICAL_TO_SURFACE:
                _add_valid_lemma(frequencies, canonical)
                i += 2
                continue
        if word.pos != "PUNCT":
            _add_valid_lemma(frequencies, word.lemma)
        i += 1
    return frequencies


# --- Baseline campione (raw, normalized, armonizzazione preposizioni) ---
def lemma_counts_spacy_raw(tokens: Sequence[Tok]) -> tuple[Counter, int]:
    lemmas = [
        t.lemma.lower() for t in tokens
        if not t.is_punct and t.lemma.strip() and any(c.isalpha() for c in t.lemma)
    ]
    return Counter(lemmas), len(lemmas)


def lemma_counts_stanza_raw(tokens: Sequence[Tok]) -> tuple[Counter, int]:
    lemmas = [
        t.lemma.lower() for t in tokens
        if t.lemma and t.lemma.strip() and any(c.isalpha() for c in t.lemma) and t.pos != "PUNCT"
    ]
    return Counter(lemmas), len(lemmas)


def normalize_counter(counter: Counter) -> Counter:
    out: Counter = Counter()
    for lemma, count in counter.items():
        normalized = normalize_lemma_punctuation(lemma)
        if normalized and any(c.isalpha() for c in normalized):
            out[normalized] += count
    return out


def sample_frequency_analysis(ctx: Context, docs: Sequence[SampleDoc]) -> dict[str, Any]:
    tables = ctx.paths.tables_dir
    raw = []
    for doc in docs:
        sp, _ = lemma_counts_spacy_raw(doc.spacy)
        st, _ = lemma_counts_stanza_raw(doc.stanza)
        raw.append(_freq_result(doc, sp, st))
    normalized = [
        _freq_result(doc, normalize_counter(r["spacy_counts"]), normalize_counter(r["stanza_counts"]))
        for doc, r in zip(docs, raw)
    ]

    def summary(results: Sequence[dict]) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "title": r["title"],
                "reference_year": r["reference_year"],
                "spacy_tokens": r["spacy_total"],
                "stanza_tokens": r["stanza_total"],
                "spacy_lemmas_distinct": r["spacy_vocabulary"],
                "stanza_lemmas_distinct": r["stanza_vocabulary"],
            }
            for r in results
        ])

    write_csv(summary(raw), tables / "sample_frequency_summary_raw.csv", ctx)
    raw_metrics = metrics_frame(raw)
    write_csv(raw_metrics, tables / "sample_frequency_metrics_raw.csv", ctx)

    top_rows, excl_rows, excl_sum = [], [], []
    for r in raw:
        comparison = lemma_comparison_table(r["spacy_counts"], r["stanza_counts"])
        for row in comparison.head(10).itertuples():
            top_rows.append({
                "title": r["title"],
                "lemma": row.lemma,
                "spacy_frequency": row.spacy_frequency,
                "stanza_frequency": row.stanza_frequency,
                "frequency_difference": row.frequency_difference,
            })
        only_sp = set(r["spacy_counts"]) - set(r["stanza_counts"])
        only_st = set(r["stanza_counts"]) - set(r["spacy_counts"])
        occ_sp = sum(r["spacy_counts"][x] for x in only_sp)
        occ_st = sum(r["stanza_counts"][x] for x in only_st)
        excl_sum.append({
            "title": r["title"],
            "spacy_only_lemmas": len(only_sp),
            "stanza_only_lemmas": len(only_st),
            "spacy_only_occurrences": occ_sp,
            "stanza_only_occurrences": occ_st,
            "spacy_only_pct": 100 * occ_sp / r["spacy_total"] if r["spacy_total"] else float("nan"),
            "stanza_only_pct": 100 * occ_st / r["stanza_total"] if r["stanza_total"] else float("nan"),
        })
        excl_rows += [
            {"title": r["title"], "model": "spaCy", "lemma": l, "frequency": r["spacy_counts"][l]}
            for l in sorted(only_sp)
        ]
        excl_rows += [
            {"title": r["title"], "model": "Stanza", "lemma": l, "frequency": r["stanza_counts"][l]}
            for l in sorted(only_st)
        ]
    write_csv(pd.DataFrame(top_rows), tables / "sample_lemma_top_differences_raw.csv", ctx)
    write_csv(pd.DataFrame(excl_sum), tables / "sample_lemma_exclusive_summary_raw.csv", ctx)
    write_csv(
        pd.DataFrame(excl_rows, columns=["title", "model", "lemma", "frequency"]),
        tables / "sample_lemma_exclusive_lemmas_raw.csv",
        ctx,
    )

    residual = set(string.punctuation + "’‘“”«»…")
    audit = [
        {"title": r["title"], "model": model, "lemma": lemma, "frequency": freq}
        for r in raw
        for model, counts in (("spaCy", r["spacy_counts"]), ("Stanza", r["stanza_counts"]))
        for lemma, freq in counts.items()
        if any(ch in residual for ch in lemma)
    ]
    write_csv(
        pd.DataFrame(audit, columns=["title", "model", "lemma", "frequency"]).sort_values(["title", "model", "lemma"]),
        tables / "sample_punctuation_audit.csv",
        ctx,
    )

    write_csv(summary(normalized), tables / "sample_frequency_summary_normalized.csv", ctx)
    norm_metrics = metrics_frame(normalized)
    write_csv(norm_metrics, tables / "sample_frequency_metrics_normalized.csv", ctx)
    return {"raw": raw, "normalized": normalized, "raw_metrics": raw_metrics, "norm_metrics": norm_metrics}


def context_from_offsets(text: str, start: Optional[int], end: Optional[int], window: int = 50) -> str:
    if start is None or end is None:
        return ""
    return text[max(0, start - window):min(len(text), end + window)]


def preposition_audit(docs: Sequence[SampleDoc]) -> pd.DataFrame:
    rows = []
    for doc in docs:
        for t in doc.spacy:
            if t.surface.lower() in ARTICULATED_SURFACES:
                rows.append({
                    "title": doc.title,
                    "model": "spaCy",
                    "kind": "single_token",
                    "surface": t.surface,
                    "canonical_form": SURFACE_TO_CANONICAL[t.surface.lower()],
                    "lemma": t.lemma.lower(),
                    "pos": t.pos,
                    "context": context_from_offsets(doc.text, t.start, t.end),
                })
        stz = doc.stanza
        for t in stz:
            if t.surface.lower() in ARTICULATED_SURFACES:
                rows.append({
                    "title": doc.title,
                    "model": "Stanza",
                    "kind": "single_token",
                    "surface": t.surface,
                    "canonical_form": SURFACE_TO_CANONICAL[t.surface.lower()],
                    "lemma": t.lemma.lower(),
                    "pos": t.pos,
                    "context": context_from_offsets(doc.text, t.start, t.end),
                })
        for a, b in zip(stz, stz[1:]):
            if a.surface.lower() in PREPOSITIONS and b.surface.lower() in ARTICLES:
                rows.append({
                    "title": doc.title,
                    "model": "Stanza",
                    "kind": "pair",
                    "surface": f"{a.surface} {b.surface}",
                    "canonical_form": f"{a.surface.lower()}+{b.surface.lower()}",
                    "lemma": f"{a.lemma}+{b.lemma}",
                    "pos": f"{a.pos}+{b.pos}",
                    "context": context_from_offsets(doc.text, a.start, b.end, 45),
                })
    return pd.DataFrame(
        rows,
        columns=["title", "model", "kind", "surface", "canonical_form", "lemma", "pos", "context"],
    )


def tokens_to_records(tokens: Sequence[Tok]) -> list[dict[str, Any]]:
    return [
        {"surface": t.surface, "lemma": t.lemma.lower().strip(), "pos": t.pos, "start": t.start, "end": t.end, "sent": t.sent}
        for t in tokens
    ]


def harmonize_records(records: Sequence[dict[str, Any]], model: str, across_sentences: bool = True) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    i, n = 0, len(records)
    while i < n:
        current = records[i]
        surface = current["surface"].lower()
        if surface in SURFACE_TO_CANONICAL:
            output.append({
                **current,
                "canonical": SURFACE_TO_CANONICAL[surface],
                "transformation": "articulated_preposition",
                "source_tokens": [current["surface"]],
            })
            i += 1
            continue
        if model == "Stanza" and i + 1 < n:
            nxt = records[i + 1]
            article = nxt["surface"].lower()
            if (
                surface in PREPOSITIONS
                and article in ARTICLES
                and current["pos"] == "ADP"
                and nxt["pos"] == "DET"
                and (across_sentences or current["sent"] == nxt["sent"])
            ):
                output.append({
                    "surface": current["surface"] + " " + nxt["surface"],
                    "lemma": current["lemma"] + "+" + nxt["lemma"],
                    "pos": current["pos"] + "+" + nxt["pos"],
                    "start": current["start"],
                    "end": nxt["end"],
                    "sent": current["sent"],
                    "canonical": surface + "+" + article,
                    "transformation": "articulated_preposition",
                    "source_tokens": [current["surface"], nxt["surface"]],
                })
                i += 2
                continue
        output.append({
            **current,
            "canonical": current["lemma"],
            "transformation": "unchanged",
            "source_tokens": [current["surface"]],
        })
        i += 1
    return output


def harmonized_counts(records: Sequence[dict[str, Any]]) -> tuple[Counter, int]:
    lemmas = [
        r["canonical"].lower()
        for r in records
        if r["pos"] != "PUNCT" and r["canonical"].strip() and any(c.isalpha() for c in r["canonical"])
    ]
    return Counter(lemmas), len(lemmas)


def cross_sentence_pairs(records: Sequence[dict[str, Any]]) -> int:
    return sum(
        1 for a, b in zip(records, records[1:])
        if a["pos"] == "ADP"
        and b["pos"] == "DET"
        and a["surface"].lower() in PREPOSITIONS
        and b["surface"].lower() in ARTICLES
        and a["sent"] != b["sent"]
    )


def validate_mapping(
    doc: SampleDoc, spacy_records: Sequence[dict], stanza_records: Sequence[dict]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = doc.text
    checked = [(r["start"], r["end"], r["surface"]) for r in spacy_records if r["start"] is not None]
    offsets_valid = sum(text[s:e] == surface for s, e, surface in checked)

    candidates = []
    for a, b in zip(stanza_records, stanza_records[1:]):
        canonical = a["surface"].lower() + "+" + b["surface"].lower()
        if a["pos"] == "ADP" and b["pos"] == "DET" and canonical in CANONICAL_TO_SURFACE:
            candidates.append({"expected": CANONICAL_TO_SURFACE[canonical], "pair": a["surface"] + " " + b["surface"]})
    occurrences = sorted(
        (
            {"surface": r["surface"].lower(), "start": r["start"], "end": r["end"], "lemma": r["lemma"]}
            for r in spacy_records
            if r["surface"].lower() in ARTICULATED_SURFACES and r["start"] is not None and r["end"] is not None
        ),
        key=lambda x: x["start"],
    )
    cursor, pair_rows = 0, []
    for candidate in candidates:
        match_index = next(
            (j for j in range(cursor, len(occurrences)) if occurrences[j]["surface"] == candidate["expected"]),
            None,
        )
        if match_index is None:
            pair_rows.append({
                "title": doc.title,
                "stanza_pair": candidate["pair"],
                "expected_surface": candidate["expected"],
                "matched": False,
                "start": None,
                "end": None,
                "spacy_lemma": None,
                "context": None,
            })
            continue
        occ = occurrences[match_index]
        cursor = match_index + 1
        pair_rows.append({
            "title": doc.title,
            "stanza_pair": candidate["pair"],
            "expected_surface": candidate["expected"],
            "matched": True,
            "start": occ["start"],
            "end": occ["end"],
            "spacy_lemma": occ["lemma"],
            "context": context_from_offsets(text, occ["start"], occ["end"], 60),
        })

    spacy_sequence = [r["surface"].lower() for r in spacy_records if r["surface"].lower() in ARTICULATED_SURFACES]
    stanza_sequence, i = [], 0
    while i < len(stanza_records):
        current = stanza_records[i]
        surface = current["surface"].lower()
        if surface in SURFACE_TO_CANONICAL:
            stanza_sequence.append(surface)
            i += 1
            continue
        if i + 1 < len(stanza_records):
            nxt = stanza_records[i + 1]
            canonical = surface + "+" + nxt["surface"].lower()
            if current["pos"] == "ADP" and nxt["pos"] == "DET" and canonical in CANONICAL_TO_SURFACE:
                stanza_sequence.append(CANONICAL_TO_SURFACE[canonical])
                i += 2
                continue
        i += 1
    stats = {
        "title": doc.title,
        "spacy_offsets_checked": len(checked),
        "spacy_offsets_valid": int(offsets_valid),
        "stanza_pairs": len(candidates),
        "stanza_pairs_matched": sum(r["matched"] for r in pair_rows),
        "spacy_sequence_count": len(spacy_sequence),
        "stanza_sequence_count": len(stanza_sequence),
        "sequence_index_matches": sum(a == b for a, b in zip(spacy_sequence, stanza_sequence)),
        "exact_sequence_match": spacy_sequence == stanza_sequence,
    }
    return stats, pair_rows


def harmonization_comparison(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    cols = ["title", "spearman_rho", "js_distance", "top20_jaccard"]
    merged = after[cols].merge(before[cols], on="title", suffixes=("_after", "_before"), validate="one_to_one")
    merged["delta_spearman"] = merged["spearman_rho_after"] - merged["spearman_rho_before"]
    merged["delta_js"] = merged["js_distance_after"] - merged["js_distance_before"]
    merged["delta_top20"] = merged["top20_jaccard_after"] - merged["top20_jaccard_before"]
    return merged


def _before_after_summary(label: str, comparison: pd.DataFrame) -> dict[str, Any]:
    return {
        "before_variant": label,
        "documents": len(comparison),
        "spearman_before": comparison["spearman_rho_before"].mean(),
        "spearman_after": comparison["spearman_rho_after"].mean(),
        "js_distance_before": comparison["js_distance_before"].mean(),
        "js_distance_after": comparison["js_distance_after"].mean(),
        "top20_jaccard_before": comparison["top20_jaccard_before"].mean(),
        "top20_jaccard_after": comparison["top20_jaccard_after"].mean(),
        "all_spearman_improved": bool((comparison["delta_spearman"] > 0).all()),
        "all_js_reduced": bool((comparison["delta_js"] < 0).all()),
    }


def preposition_harmonization(ctx: Context, docs: Sequence[SampleDoc], freq: dict[str, Any]) -> dict[str, Any]:
    tables = ctx.paths.tables_dir
    write_csv(preposition_audit(docs), tables / "preposition_audit.csv", ctx)

    audit_rows, validation_rows, pair_rows, transform_rows, results = [], [], [], [], []
    cross = 0
    for doc in docs:
        sp_rec, st_rec = tokens_to_records(doc.spacy), tokens_to_records(doc.stanza)
        sp_h = harmonize_records(sp_rec, "spaCy", across_sentences=True)
        st_h = harmonize_records(st_rec, "Stanza", across_sentences=True)
        cross += cross_sentence_pairs(st_rec)
        for model, original, records in (("spaCy", sp_rec, sp_h), ("Stanza", st_rec, st_h)):
            transformed = [r for r in records if r["transformation"] == "articulated_preposition"]
            audit_rows.append({
                "title": doc.title,
                "model": model,
                "original_tokens": len(original),
                "harmonized_units": len(records),
                "articulated_prepositions": len(transformed),
                "distinct_canonical_forms": len({r["canonical"] for r in transformed}),
            })
        for r in st_h:
            if r["transformation"] == "articulated_preposition":
                transform_rows.append({
                    "title": doc.title,
                    "reference_year": doc.reference_year,
                    "surface": r["surface"],
                    "source_tokens": " + ".join(r["source_tokens"]),
                    "canonical": r["canonical"],
                    "lemma": r["lemma"],
                    "pos": r["pos"],
                    "context": context_from_offsets(doc.text, r["start"], r["end"], 100),
                })
        stats, pairs = validate_mapping(doc, sp_rec, st_rec)
        validation_rows.append(stats)
        pair_rows += pairs
        sp_f, sp_t = harmonized_counts(sp_h)
        st_f, st_t = harmonized_counts(st_h)
        results.append({
            "filename": doc.filename,
            "title": doc.title,
            "reference_year": doc.reference_year,
            "spacy_counts": sp_f,
            "stanza_counts": st_f,
            "spacy_total": sp_t,
            "stanza_total": st_t,
            "spacy_vocabulary": len(sp_f),
            "stanza_vocabulary": len(st_f),
        })

    write_csv(pd.DataFrame(audit_rows), tables / "preposition_harmonization_audit.csv", ctx)
    transform_df = pd.DataFrame(transform_rows)
    if not transform_df.empty:
        n = PREPOSITION_SAMPLE_PER_TITLE
        if (transform_df.groupby("title").size() >= n).all():
            picked = transform_df.groupby("title", group_keys=False).sample(n=n, random_state=REVIEW_RANDOM_STATE)
        else:
            picked = pd.concat([
                g.sample(n=min(n, len(g)), random_state=REVIEW_RANDOM_STATE)
                for _, g in transform_df.groupby("title")
            ])
        write_csv(picked.reset_index(drop=True), tables / "preposition_transformations_sample.csv", ctx)
    validation_df = pd.DataFrame(validation_rows)
    write_csv(validation_df, tables / "preposition_mapping_validation.csv", ctx)
    write_csv(pd.DataFrame(pair_rows), tables / "preposition_alignment_pairs.csv", ctx)
    LOG.info("Coppie ADP+DET di Stanza che attraversano un confine di frase (campione): %d", cross)

    harm_summary = pd.DataFrame([
        {
            "title": r["title"],
            "spacy_occurrences": r["spacy_total"],
            "stanza_occurrences": r["stanza_total"],
            "spacy_distinct_lemmas": r["spacy_vocabulary"],
            "stanza_distinct_lemmas": r["stanza_vocabulary"],
        }
        for r in results
    ])
    write_csv(harm_summary, tables / "harmonized_frequency_summary.csv", ctx)
    after = metrics_frame(results)
    write_csv(after, tables / "harmonized_metrics.csv", ctx)

    variants = {"punct_normalized": freq["norm_metrics"], "raw": freq["raw_metrics"]}
    summaries, comparisons = [], {}
    for label, before in variants.items():
        comparison = harmonization_comparison(before, after)
        comparisons[label] = comparison
        write_csv(comparison, tables / f"harmonization_before_after_{label}.csv", ctx)
        summaries.append(_before_after_summary(label, comparison))
    hard = pd.DataFrame([
        {"title": t, "spearman_rho": v[0], "js_distance": v[1], "top20_jaccard": v[2]}
        for t, v in NOTEBOOK_HARDCODED_BEFORE.items()
    ])
    summaries.append(_before_after_summary("notebook_hardcoded_cell106", harmonization_comparison(hard, after)))
    summary_df = pd.DataFrame(summaries)
    summary_df["note"] = (
        "js_distance = distanza JS (base 2); js_divergence = distance**2. "
        "'notebook_hardcoded_cell106' = valori scritti a mano, solo per confronto"
    )
    write_csv(summary_df, tables / "harmonization_summary.csv", ctx)

    ref = REFERENCE_HARMONIZATION
    by_label = {s["before_variant"]: s for s in summaries}
    t = lambda key: {label: s[key] for label, s in by_label.items()}  # noqa: E731
    ctx.checks.check("harmonization.before_spearman", ref["before_spearman"], t("spearman_before"), 6e-5)
    ctx.checks.check(
        "harmonization.before_js_distance",
        ref["before_js"],
        t("js_distance_before"),
        6e-5,
        "il riferimento 'JS divergence' coincide con la media della DISTANZA",
    )
    ctx.checks.check(
        "harmonization.before_top20_jaccard",
        ref["before_jaccard"],
        t("top20_jaccard_before"),
        6e-5,
        "i valori hard-coded della cella 106 danno 0,7705, non 0,7833",
    )
    ctx.checks.check(
        "harmonization.after_spearman",
        ref["after_spearman"],
        {"after": by_label["punct_normalized"]["spearman_after"]},
        6e-5,
    )
    ctx.checks.check(
        "harmonization.after_js_distance",
        ref["after_js"],
        {
            "distance": by_label["punct_normalized"]["js_distance_after"],
            "divergence(d^2)": float(after["js_divergence"].mean()),
        },
        6e-5,
    )
    ctx.checks.check(
        "harmonization.after_top20_jaccard",
        ref["after_jaccard"],
        {"after": by_label["punct_normalized"]["top20_jaccard_after"]},
        6e-5,
    )
    for label in ("punct_normalized", "raw"):
        ctx.checks.check(
            f"harmonization.all_spearman_improved[{label}]",
            1.0,
            {"bool": float(by_label[label]["all_spearman_improved"])},
            0.0,
            "tutti e sei i documenti migliorano",
        )
        ctx.checks.check(
            f"harmonization.all_js_reduced[{label}]",
            1.0,
            {"bool": float(by_label[label]["all_js_reduced"])},
            0.0,
        )
    totals_raw = lambda key: {  # noqa: E731
        "raw": float(sum(r[key] for r in freq["raw"])),
        "punct_normalized": float(sum(r[key] for r in freq["normalized"])),
    }
    ctx.checks.check("frequencies.raw_spacy_total", ref["raw_spacy_total"], totals_raw("spacy_total"), 0)
    ctx.checks.check("frequencies.raw_stanza_total", ref["raw_stanza_total"], totals_raw("stanza_total"), 0)
    ctx.checks.check(
        "frequencies.raw_total_difference",
        ref["raw_total_difference"],
        {k: totals_raw("stanza_total")[k] - totals_raw("spacy_total")[k] for k in ("raw", "punct_normalized")},
        0,
    )

    harm_spacy = float(sum(r["spacy_total"] for r in results))
    harm_stanza = float(sum(r["stanza_total"] for r in results))
    ctx.checks.check("frequencies.harmonized_spacy_total", ref["harmonized_spacy_total"], {"harmonized": harm_spacy}, 0)
    ctx.checks.check("frequencies.harmonized_stanza_total", ref["harmonized_stanza_total"], {"harmonized": harm_stanza}, 0)
    ctx.checks.check(
        "frequencies.harmonized_total_difference",
        ref["harmonized_total_difference"],
        {"harmonized": harm_stanza - harm_spacy},
        0,
    )
    ctx.checks.check(
        "preposition.mapping_matches",
        ref["mapping_matches"],
        {
            "stanza_pairs_matched": float(validation_df["stanza_pairs_matched"].sum()),
            "sequence_index_matches": float(validation_df["sequence_index_matches"].sum()),
        },
        0,
        "104/104 attesi",
    )
    ctx.checks.check(
        "preposition.mapping_total",
        ref["mapping_total"],
        {
            "stanza_pairs": float(validation_df["stanza_pairs"].sum()),
            "spacy_sequence_count": float(validation_df["spacy_sequence_count"].sum()),
        },
        0,
    )
    ctx.checks.check(
        "preposition.offsets_all_valid",
        0.0,
        {"invalid": float((validation_df["spacy_offsets_checked"] - validation_df["spacy_offsets_valid"]).sum())},
        0,
    )
    return {
        "results": results,
        "after_metrics": after,
        "summary": summary_df,
        "validation": validation_df,
        "comparisons": comparisons,
        "cross_sentence_pairs": cross,
    }


# --- Pipeline v2 (solo per esperimenti di sensibilita' in directory separate, mai sul checkpoint v1) ---
EXTENDED_SURFACE_TO_CANONICAL: dict[str, str] = {
    **SURFACE_TO_CANONICAL,
    "collo": "con+lo",
    "colla": "con+la",
    "cogli": "con+gli",
    "colle": "con+le",
    "co'": "con+i",
    "pel": "per+il",
    "pello": "per+lo",
    "pella": "per+la",
    "pei": "per+i",
    "pegli": "per+gli",
    "pelle": "per+le",
    "dell'": "di+il",
    "all'": "a+il",
    "dall'": "da+il",
    "nell'": "in+il",
    "sull'": "su+il",
    "coll'": "con+il",
    "de'": "di+i",
    "a'": "a+i",
    "da'": "da+i",
    "ne'": "in+i",
    "su'": "su+i",
}
EXTENDED_PAIR_PREPOSITIONS = frozenset({"di", "a", "da", "in", "su", "con", "per"})
EXTENDED_PAIR_ARTICLES = frozenset({"il", "lo", "la", "i", "gli", "le", "l'"})


def normalize_lemma_punctuation_v2(lemma: str, normalize_apostrophes: bool = True) -> str:
    text = lemma.strip()
    if normalize_apostrophes:
        text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"\(\d+\)?[^\w'’]*$", "", text)
    text = re.sub(r"^[^\w'’]+", "", text)
    text = re.sub(r"[^\w'’]+$", "", text)
    return text.lower()


def counter_v2(
    tokens: Sequence[Tok],
    model: str,
    *,
    extended_preps: bool = True,
    punct_v2: bool = True,
    pos_guard_single: bool = False,
    across_sentences: bool = False,
) -> Counter:
    """Contatore sperimentale v2 per analisi di sensibilita' (E1/E3)."""
    surf_map = EXTENDED_SURFACE_TO_CANONICAL if extended_preps else SURFACE_TO_CANONICAL
    pair_preps = EXTENDED_PAIR_PREPOSITIONS if extended_preps else PREPOSITIONS
    pair_arts = EXTENDED_PAIR_ARTICLES if extended_preps else ARTICLES

    def norm_surf(s: str) -> str:
        return s.replace("\u2019", "'").replace("\u2018", "'").lower()

    def add(cnt: Counter, raw_lemma: str) -> None:
        if not raw_lemma:
            return
        cleaned = (
            normalize_lemma_punctuation_v2(raw_lemma) if punct_v2 else normalize_lemma_punctuation(raw_lemma)
        )
        if cleaned and any(c.isalpha() for c in cleaned):
            cnt[cleaned] += 1

    freq: Counter = Counter()
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        is_p = tok.is_punct or tok.pos == "PUNCT"
        if is_p:
            i += 1
            continue
        surf = norm_surf(tok.surface) if punct_v2 else tok.surface.lower()
        if surf in surf_map and (not pos_guard_single or tok.pos == "ADP"):
            add(freq, surf_map[surf])
            i += 1
            continue
        if model == "Stanza" and i + 1 < n and (across_sentences or tokens[i + 1].sent == tok.sent):
            nxt = tokens[i + 1]
            art = norm_surf(nxt.surface) if punct_v2 else nxt.surface.lower()
            if tok.pos == "ADP" and nxt.pos == "DET" and surf in pair_preps and art in pair_arts:
                canon_art = "il" if art == "l'" else art
                canon = f"{surf}+{canon_art}"
                if extended_preps or canon in CANONICAL_TO_SURFACE:
                    add(freq, canon)
                    i += 2
                    continue
        add(freq, tok.lemma)
        i += 1
    return freq
