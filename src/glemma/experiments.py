from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lxml import etree
from tqdm.auto import tqdm

from glemma.config import LOG, Paths, SPACY_MODEL, SAMPLE_CHARS, require
from glemma.corpus import build_corpus_df, ensure_catalog, index_level1_xml, load_or_extract_texts, read_metadata
from glemma.harmonization import (
    EXTENDED_SURFACE_TO_CANONICAL,
    counter_v2,
    harmonize_records,
    harmonized_counts,
    lemma_counts_spacy_raw,
    lemma_counts_stanza_raw,
    normalize_counter,
    tokens_to_records,
)
from glemma.metrics import distribution_metrics, distribution_metrics_extended
from glemma.nlp import ModelProvider, Tok, annotate_spacy, annotate_stanza, load_models
from glemma.sample import align_tokens, classify_divergence, select_sample_documents


def year_to_period(year: int) -> str:
    if year <= 1859:
        return "1840-1859 (T1)"
    if year <= 1879:
        return "1860-1879 (T2)"
    if year <= 1899:
        return "1880-1899 (T3)"
    return "1900-1926 (T4)"


def _tok_to_list(t: Tok) -> list[Any]:
    return [t.surface, t.pos, t.lemma, t.start, t.end, t.is_punct, t.sent]


def _list_to_tok(row: list[Any]) -> Tok:
    return Tok(row[0], row[1], row[2], row[3], row[4], bool(row[5]), int(row[6]))


def _extract_window(text: str, ratio: float, target_chars: int = 2000) -> tuple[int, int, str]:
    n = len(text)
    raw_start = min(max(0, int(n * ratio)), max(0, n - target_chars - 50))
    if raw_start > 0:
        sp = text.find(" ", raw_start)
        start = sp + 1 if (sp != -1 and sp - raw_start < 80) else raw_start
    else:
        start = 0
    raw_end = min(n, start + target_chars)
    if raw_end < n:
        sp_end = text.rfind(" ", start, min(n, raw_end + 60))
        end = sp_end if sp_end > start + target_chars // 2 else raw_end
    else:
        end = n
    return start, end, text[start:end].strip()


def run_d1_benchmark(root: Path, corpus_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """D1: verifica equivalenza POS/lemma e speedup disabilitando ner/parser su spaCy."""
    import spacy
    import torch

    sample_texts = [t[:SAMPLE_CHARS] for t in corpus_df.sort_values("words").head(6)["text"].tolist()]
    short_novels = corpus_df.sort_values("words").head(3)["text"].tolist()
    bench_texts = sample_texts + short_novels
    max_len = max(len(t) for t in bench_texts) + 1000
    if torch.cuda.is_available():
        spacy.prefer_gpu()

    configs = [("full_pipeline", []), ("disable_ner", ["ner"]), ("disable_ner_parser", ["ner", "parser"])]
    ref_tokens: list[list[tuple[str, str, str, int, int, bool]]] = []
    rows = []
    for label, disabled in configs:
        nlp = spacy.load(SPACY_MODEL, disable=disabled)
        nlp.max_length = max(nlp.max_length, max_len)
        _ = list(nlp(bench_texts[0]))  # warmup
        t0 = time.perf_counter()
        cur_tokens = [
            [(t.text, t.pos_, t.lemma_, t.idx, t.idx + len(t.text), bool(t.is_punct)) for t in nlp(txt) if not t.is_space]
            for txt in bench_texts
        ]
        elapsed = time.perf_counter() - t0
        if label == "full_pipeline":
            ref_tokens = cur_tokens
            base_time = elapsed
            exact_match = True
            pos_diff = lemma_diff = tok_count_diff = 0
        else:
            tok_count_diff = sum(abs(len(a) - len(b)) for a, b in zip(ref_tokens, cur_tokens))
            pos_diff = sum(
                1 for a, b in zip(ref_tokens, cur_tokens)
                for x, y in zip(a, b) if x[1] != y[1]
            )
            lemma_diff = sum(
                1 for a, b in zip(ref_tokens, cur_tokens)
                for x, y in zip(a, b) if x[2] != y[2]
            )
            exact_match = (cur_tokens == ref_tokens)
        rows.append({
            "config": label,
            "disabled": ",".join(disabled) if disabled else "none",
            "texts": len(bench_texts),
            "chars": sum(len(t) for t in bench_texts),
            "elapsed_seconds": round(elapsed, 4),
            "speedup_vs_full": round(base_time / elapsed, 3) if elapsed > 0 else float("nan"),
            "exact_token_match": exact_match,
            "token_count_diff": tok_count_diff,
            "pos_diffs": pos_diff,
            "lemma_diffs": lemma_diff,
        })
        del nlp
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "d1_spacy_benchmark.csv", index=False, encoding="utf-8")
    return df


def run_e1_posthoc_and_xml_audit(
    paths: Paths,
    metadata: pd.DataFrame,
    corpus_df: pd.DataFrame,
    xml_index: dict[str, Path],
    out_dir: Path,
    models: Any,
) -> dict[str, Any]:
    # E1a: audit qualita' metadati
    meta_rows = []
    for r in metadata.itertuples(index=False):
        fn = r.filename
        yr = int(getattr(r, "_4")) if hasattr(r, "_4") else int(metadata.loc[metadata["filename"] == fn, "reference-year"].iloc[0])
        ts = metadata.loc[metadata["filename"] == fn, "time-slot"].iloc[0]
        auth = metadata.loc[metadata["filename"] == fn, "author-name"].iloc[0]
        expected_ts = year_to_period(yr).split()[-1].strip("()")
        issues = []
        if ts != expected_ts:
            issues.append(f"time_slot_mismatch({ts}!={expected_ts}_for_{yr})")
        if pd.isna(auth) or not str(auth).strip():
            issues.append("missing_author")
        elif "," not in str(auth):
            issues.append("nonstandard_author")
        elif str(auth) != str(auth).strip():
            issues.append("trailing_whitespace_author")
        if issues:
            meta_rows.append({"filename": fn, "reference_year": yr, "upstream_time_slot": ts,
                              "expected_time_slot": expected_ts, "author_name": "" if pd.isna(auth) else auth,
                              "issues": "; ".join(issues)})
    meta_audit = pd.DataFrame(meta_rows)
    meta_audit.to_csv(out_dir / "e1_metadata_audit.csv", index=False, encoding="utf-8")

    # E1b: checkpoint timing + metriche per periodo corretto + breakdown divergenze + sensibilita' aggregata
    ckpt_rows = [json.loads(l) for l in paths.frequencies_jsonl.open("r", encoding="utf-8") if l.strip()]
    timing_df = pd.DataFrame([{
        "filename": r["filename"],
        "reference_year": r["reference_year"],
        "characters": r["characters"],
        "words": r["words"],
        "elapsed_seconds": r.get("elapsed_seconds"),
        "processed_at": r.get("processed_at"),
    } for r in ckpt_rows])
    timing_df.to_csv(out_dir / "e1_corpus_checkpoint_timing.csv", index=False, encoding="utf-8")

    by_novel = pd.read_csv(paths.root / "results" / "tables" / "corpus_metrics_by_novel.csv")
    by_novel["corrected_period"] = by_novel["reference_year"].map(year_to_period)
    by_novel = by_novel.merge(corpus_df[["filename", "words", "characters"]], on="filename", how="left")
    period_rows = []
    for period, grp in by_novel.groupby("corrected_period", sort=True):
        w = grp["words"].to_numpy(dtype=float)
        period_rows.append({
            "corrected_period": period,
            "novels": len(grp),
            "spearman_mean": grp["spearman_rho"].mean(),
            "spearman_weighted": float(np.average(grp["spearman_rho"], weights=w)),
            "js_distance_mean": grp["js_distance"].mean(),
            "js_distance_weighted": float(np.average(grp["js_distance"], weights=w)),
            "top20_jaccard_mean": grp["top20_jaccard"].mean(),
            "total_difference_mean": grp["total_difference"].mean(),
        })
    pd.DataFrame(period_rows).to_csv(out_dir / "e1_corpus_metrics_corrected_periods.csv", index=False, encoding="utf-8")

    agg = pd.read_csv(paths.aggregate_csv)
    agg["lemma"] = agg["lemma"].fillna("").astype(str)
    sp_tot = int(agg["spacy_frequency"].sum())
    st_tot = int(agg["stanza_frequency"].sum())

    # Classificazione delle divergenze sull'aggregato
    space_prep = agg[agg["lemma"].isin(["di il", "a il", "in il", "da il", "su il", "con il", "per il"])]
    unclosed_paren = agg[agg["lemma"].str.contains(r"\(\d+$", regex=True)]
    sp_only = agg[agg["stanza_frequency"] == 0]
    st_only = agg[agg["spacy_frequency"] == 0]
    shared = agg[(agg["spacy_frequency"] > 0) & (agg["stanza_frequency"] > 0)]

    breakdown = pd.DataFrame([
        {"category": "all_lemmas", "distinct_lemmas": len(agg), "spacy_occ": int(agg["spacy_frequency"].sum()),
         "stanza_occ": int(agg["stanza_frequency"].sum()), "net_diff_stanza_minus_spacy": st_tot - sp_tot},
        {"category": "shared_lemmas", "distinct_lemmas": len(shared), "spacy_occ": int(shared["spacy_frequency"].sum()),
         "stanza_occ": int(shared["stanza_frequency"].sum()),
         "net_diff_stanza_minus_spacy": int(shared["frequency_difference"].sum())},
        {"category": "spacy_exclusive_lemmas", "distinct_lemmas": len(sp_only),
         "spacy_occ": int(sp_only["spacy_frequency"].sum()), "stanza_occ": 0,
         "net_diff_stanza_minus_spacy": int(sp_only["frequency_difference"].sum())},
        {"category": "stanza_exclusive_lemmas", "distinct_lemmas": len(st_only),
         "spacy_occ": 0, "stanza_occ": int(st_only["stanza_frequency"].sum()),
         "net_diff_stanza_minus_spacy": int(st_only["frequency_difference"].sum())},
        {"category": "spacy_unharmonized_space_preps (di il, a il, ...)", "distinct_lemmas": len(space_prep),
         "spacy_occ": int(space_prep["spacy_frequency"].sum()), "stanza_occ": int(space_prep["stanza_frequency"].sum()),
         "net_diff_stanza_minus_spacy": int(space_prep["frequency_difference"].sum())},
        {"category": "unclosed_footnote_parens (es. fidia(1)", "distinct_lemmas": len(unclosed_paren),
         "spacy_occ": int(unclosed_paren["spacy_frequency"].sum()), "stanza_occ": int(unclosed_paren["stanza_frequency"].sum()),
         "net_diff_stanza_minus_spacy": int(unclosed_paren["frequency_difference"].sum())},
    ])
    breakdown.to_csv(out_dir / "e1_corpus_discrepancy_breakdown.csv", index=False, encoding="utf-8")

    sp_counter_all = Counter(dict(zip(agg["lemma"], agg["spacy_frequency"])))
    st_counter_all = Counter(dict(zip(agg["lemma"], agg["stanza_frequency"])))
    sens_rows = []
    for min_f in (1, 2, 5, 10, 50):
        sp_f = Counter({k: v for k, v in sp_counter_all.items() if v >= min_f})
        st_f = Counter({k: v for k, v in st_counter_all.items() if v >= min_f})
        sens_rows.append({"filter": f"freq_ge_{min_f}", **distribution_metrics_extended(sp_f, st_f, k=20)})
    for k_val in (20, 50, 100, 500):
        m = distribution_metrics_extended(sp_counter_all, st_counter_all, k=k_val)
        sens_rows.append({
            "filter": f"top_{k_val}",
            "spearman_rho": m["spearman_rho"],
            "spearman_shared": m["spearman_shared"],
            "js_distance": m["js_distance"],
            "top_det_jaccard": m[f"top{k_val}_det_jaccard"],
            "shared_vocabulary": m["shared_vocabulary"],
            "union_vocabulary": m["union_vocabulary"],
        })
    pd.DataFrame(sens_rows).to_csv(out_dir / "e1_corpus_sensitivity.csv", index=False, encoding="utf-8")

    # E1c: XML TEI inline word-split audit
    word_char_re = re.compile(r"[\w'\u2019]$")
    word_char_start = re.compile(r"^[\w'\u2019]")
    xml_splits = Counter()
    xml_examples = []
    for fn, p in sorted(xml_index.items()):
        root = etree.parse(str(p)).getroot()
        for b in root.xpath("//*[local-name()='text']/*[local-name()='body']"):
            for el in b.iter():
                if not isinstance(el.tag, str):
                    continue
                t = etree.QName(el).localname
                if t not in ("p", "head", "l", "quote", "emph", "hi", "foreign"):
                    continue
                if el.text and word_char_re.search(el.text) and len(el):
                    ch = el[0]
                    if isinstance(ch.tag, str) and ch.text and word_char_start.search(ch.text):
                        xml_splits[(t, etree.QName(ch).localname, "open_word_split")] += 1
                        if len(xml_examples) < 15:
                            xml_examples.append((fn, t, etree.QName(ch).localname, "open", el.text[-15:], ch.text[:15]))
                for ch in el:
                    if isinstance(ch.tag, str) and ch.tail and word_char_start.search(ch.tail):
                        lt = "".join(ch.itertext())
                        if lt and word_char_re.search(lt):
                            xml_splits[(t, etree.QName(ch).localname, "close_word_split")] += 1
                            if len(xml_examples) < 15:
                                xml_examples.append((fn, t, etree.QName(ch).localname, "close", lt[-15:], ch.tail[:15]))
    pd.DataFrame([
        {"parent_tag": k[0], "child_tag": k[1], "side": k[2], "count": v}
        for k, v in xml_splits.most_common()
    ]).to_csv(out_dir / "e1_tei_inline_word_splits.csv", index=False, encoding="utf-8")

    # E1d: Analisi controllata sul campione dei 6 romanzi storici (con/senza PUNCT, confronto omogeneo)
    first = str(corpus_df.iloc[0]["filename"])
    sample_df = select_sample_documents(corpus_df, first)
    docs_data = []
    for r in sample_df.itertuples():
        txt = r.text[:SAMPLE_CHARS]
        docs_data.append((r.filename, r.title, int(r.reference_year), txt,
                          annotate_spacy(models.spacy_nlp, txt), annotate_stanza(models.stanza_nlp, txt)))

    ag_rows = []
    for fn, title, yr, txt, sp_toks, st_toks in docs_data:
        al_all, un_all = align_tokens(sp_toks, st_toks)
        sp_nop = [t for t in sp_toks if not (t.is_punct or t.pos == "PUNCT")]
        st_nop = [t for t in st_toks if t.pos != "PUNCT"]
        al_nop, un_nop = align_tokens(sp_nop, st_nop)
        ag_rows.append({
            "title": title,
            "reference_year": yr,
            "aligned_all": len(al_all),
            "unaligned_groups_all": len(un_all),
            "pos_agr_all_pct": np.mean([x["spacy_pos"] == x["stanza_pos"] for x in al_all]) * 100,
            "lemma_ci_all_pct": np.mean([x["spacy_lemma"].casefold() == x["stanza_lemma"].casefold() for x in al_all]) * 100,
            "aligned_no_punct": len(al_nop),
            "unaligned_groups_no_punct": len(un_nop),
            "alignment_coverage_spacy_no_punct_pct": len(al_nop) / len(sp_nop) * 100,
            "pos_agr_no_punct_pct": np.mean([x["spacy_pos"] == x["stanza_pos"] for x in al_nop]) * 100,
            "lemma_exact_no_punct_pct": np.mean([x["spacy_lemma"] == x["stanza_lemma"] for x in al_nop]) * 100,
            "lemma_ci_no_punct_pct": np.mean([x["spacy_lemma"].casefold() == x["stanza_lemma"].casefold() for x in al_nop]) * 100,
        })
    pd.DataFrame(ag_rows).to_csv(out_dir / "e1_sample_agreement_punct_vs_nopunct.csv", index=False, encoding="utf-8")

    # Confronto omogeneo before/after sulle 6 varianti
    ctrl_rows = []
    for variant in (
        "raw",
        "punct_v1",
        "harmonized_raw_across_true",
        "harmonized_punct_v1_across_true",
        "harmonized_corpus_v1",
        "harmonized_v2_no_guard",
        "harmonized_v2_pos_guard",
    ):
        per_doc = []
        agg_sp, agg_st = Counter(), Counter()
        for fn, title, yr, txt, sp_toks, st_toks in docs_data:
            if variant == "raw":
                sp_c, _ = lemma_counts_spacy_raw(sp_toks)
                st_c, _ = lemma_counts_stanza_raw(st_toks)
            elif variant == "punct_v1":
                sp_r, _ = lemma_counts_spacy_raw(sp_toks)
                st_r, _ = lemma_counts_stanza_raw(st_toks)
                sp_c, st_c = normalize_counter(sp_r), normalize_counter(st_r)
            elif variant == "harmonized_raw_across_true":
                sp_c, _ = harmonized_counts(harmonize_records(tokens_to_records(sp_toks), "spaCy", across_sentences=True))
                st_c, _ = harmonized_counts(harmonize_records(tokens_to_records(st_toks), "Stanza", across_sentences=True))
            elif variant == "harmonized_punct_v1_across_true":
                sp_h, _ = harmonized_counts(harmonize_records(tokens_to_records(sp_toks), "spaCy", across_sentences=True))
                st_h, _ = harmonized_counts(harmonize_records(tokens_to_records(st_toks), "Stanza", across_sentences=True))
                sp_c, st_c = normalize_counter(sp_h), normalize_counter(st_h)
            elif variant == "harmonized_corpus_v1":
                sp_c = counter_v2(sp_toks, "spaCy", extended_preps=False, punct_v2=False, across_sentences=False)
                st_c = counter_v2(st_toks, "Stanza", extended_preps=False, punct_v2=False, across_sentences=False)
            elif variant == "harmonized_v2_no_guard":
                sp_c = counter_v2(sp_toks, "spaCy", extended_preps=True, punct_v2=True, pos_guard_single=False)
                st_c = counter_v2(st_toks, "Stanza", extended_preps=True, punct_v2=True, pos_guard_single=False)
            else:
                sp_c = counter_v2(sp_toks, "spaCy", extended_preps=True, punct_v2=True, pos_guard_single=True)
                st_c = counter_v2(st_toks, "Stanza", extended_preps=True, punct_v2=True, pos_guard_single=True)
            agg_sp.update(sp_c)
            agg_st.update(st_c)
            per_doc.append({"sp_tot": sum(sp_c.values()), "st_tot": sum(st_c.values()), **distribution_metrics_extended(sp_c, st_c)})
        pdf = pd.DataFrame(per_doc)
        ctrl_rows.append({
            "variant": variant,
            "spacy_total": int(pdf["sp_tot"].sum()),
            "stanza_total": int(pdf["st_tot"].sum()),
            "abs_diff": int(abs(pdf["st_tot"].sum() - pdf["sp_tot"].sum())),
            "mean_spearman": pdf["spearman_rho"].mean(),
            "mean_spearman_shared": pdf["spearman_shared"].mean(),
            "mean_js_distance": pdf["js_distance"].mean(),
            "mean_top20_jaccard": pdf["top20_jaccard"].mean(),
            "mean_top20_det_jaccard": pdf["top20_det_jaccard"].mean(),
            "docs_with_top20_ties": int(pdf["top20_tie_affected"].sum()),
            "agg_spearman": distribution_metrics(agg_sp, agg_st)["spearman_rho"],
            "agg_js_distance": distribution_metrics(agg_sp, agg_st)["js_distance"],
        })
    pd.DataFrame(ctrl_rows).to_csv(out_dir / "e1_sample_controlled_comparison.csv", index=False, encoding="utf-8")
    return {"xml_inline_word_splits": dict(xml_splits)}


def _classify_unaligned_group(sp_surfs: list[str], st_surfs: list[str]) -> str:
    sp_j = " ".join(sp_surfs).lower().replace("\u2019", "'")
    st_j = " ".join(st_surfs).lower().replace("\u2019", "'")
    if any(s in EXTENDED_SURFACE_TO_CANONICAL for s in sp_j.split()):
        return "articulated_or_elided_preposition"
    if len(sp_surfs) == 1 and len(st_surfs) == 2 and st_surfs[1].lower() in {"mi", "ti", "si", "ci", "vi", "lo", "la", "li", "le", "gli", "ne"}:
        return "enclitic_verb_mwt"
    if any(c in sp_j + st_j for c in ("'", '"', "«", "»", "…", "-", "—", ".", ",", ";", ":", "!", "?")):
        return "apostrophe_or_punctuation"
    return "other_tokenization"


def _classify_substantive_divergence(row: dict[str, Any]) -> str:
    tok = row["token"].lower().replace("\u2019", "'")
    sp_l = row["spacy_lemma"].lower().replace("\u2019", "'")
    st_l = row["stanza_lemma"].lower().replace("\u2019", "'")
    if row["spacy_lemma"].lower() != row["stanza_lemma"].lower() and sp_l == st_l:
        return "apostrophe_glyph_only"
    if sp_l.replace("è", "é").replace("ì", "í") == st_l.replace("è", "é").replace("ì", "í") and sp_l != st_l:
        return "diacritic_or_accent_variant"
    if tok in EXTENDED_SURFACE_TO_CANONICAL or sp_l in {"di il", "a il", "in il", "da il", "su il", "con il", "per il"}:
        return "elided_or_archaic_preposition"
    if row["spacy_pos"] != row["stanza_pos"]:
        return "pos_ambiguity"
    if row["spacy_pos"] == "PROPN" or row["stanza_pos"] == "PROPN" or row["spacy_pos"] == "X" or row["stanza_pos"] == "X":
        return "proper_noun_or_foreign"
    if tok.endswith(("ar", "er", "ir")) and (sp_l == tok or st_l == tok):
        return "apocope"
    if row["spacy_pos"] in {"VERB", "AUX"}:
        return "verbal_inflection_or_enclitic"
    return "lexical_or_morphological_other"


def run_e2_e3_stratified_and_e4(
    paths: Paths,
    corpus_df: pd.DataFrame,
    data_exp_dir: Path,
    out_dir: Path,
    ann_dir: Path,
    models: Any,
) -> None:
    data_exp_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    tokens_jsonl = data_exp_dir / "e2_stratified_sample_tokens.jsonl"

    extracts = []
    if tokens_jsonl.exists():
        LOG.info("Riuso annotazioni E2 esistenti in %s", tokens_jsonl)
        for line in tokens_jsonl.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                rec["spacy_toks"] = [_list_to_tok(x) for x in rec["spacy"]]
                rec["stanza_toks"] = [_list_to_tok(x) for x in rec["stanza"]]
                extracts.append(rec)
    else:
        records_to_write = []
        for row in tqdm(list(corpus_df.itertuples()), desc="E2 campione stratificato (70x2)", unit="romanzo"):
            period = year_to_period(int(row.reference_year))
            for win_name, ratio in (("early_25pct", 0.25), ("late_65pct", 0.65)):
                s, e, chunk = _extract_window(row.text, ratio, target_chars=SAMPLE_CHARS)
                sp = annotate_spacy(models.spacy_nlp, chunk)
                st = annotate_stanza(models.stanza_nlp, chunk)
                rec = {
                    "extract_id": f"{row.filename}__{win_name}",
                    "filename": row.filename,
                    "title": row.title,
                    "author": "" if pd.isna(row.author) else str(row.author),
                    "reference_year": int(row.reference_year),
                    "time_slot_upstream": row.time_slot,
                    "period": period,
                    "window": win_name,
                    "char_start": s,
                    "char_end": e,
                    "characters": len(chunk),
                    "text": chunk,
                    "spacy": [_tok_to_list(t) for t in sp],
                    "stanza": [_tok_to_list(t) for t in st],
                }
                records_to_write.append(rec)
                extracts.append({**rec, "spacy_toks": sp, "stanza_toks": st})
        with tokens_jsonl.open("w", encoding="utf-8") as fh:
            for r in records_to_write:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        LOG.info("Scritto %s (%d estratti)", tokens_jsonl, len(records_to_write))

    # Analisi E2 token-a-token
    extract_rows, all_aligned_nop, all_unaligned, all_divergences = [], [], [], []
    for rec in extracts:
        sp_all, st_all = rec["spacy_toks"], rec["stanza_toks"]
        sp_nop = [t for t in sp_all if not (t.is_punct or t.pos == "PUNCT")]
        st_nop = [t for t in st_all if t.pos != "PUNCT"]

        al_all, un_all = align_tokens(sp_all, st_all)
        al_nop, un_nop = align_tokens(sp_nop, st_nop)
        for row in al_nop:
            row_ext = {
                **row,
                "extract_id": rec["extract_id"],
                "filename": rec["filename"],
                "title": rec["title"],
                "reference_year": rec["reference_year"],
                "period": rec["period"],
                "window": rec["window"],
                "text": rec["text"],
                "pos_match": row["spacy_pos"] == row["stanza_pos"],
                "lemma_exact_match": row["spacy_lemma"] == row["stanza_lemma"],
                "lemma_ci_match": row["spacy_lemma"].casefold() == row["stanza_lemma"].casefold(),
            }
            all_aligned_nop.append(row_ext)
            if not row_ext["lemma_ci_match"]:
                all_divergences.append({
                    **row_ext,
                    "divergence_category": _classify_substantive_divergence(row_ext),
                })

        for g in un_nop:
            all_unaligned.append({
                "extract_id": rec["extract_id"],
                "filename": rec["filename"],
                "title": rec["title"],
                "reference_year": rec["reference_year"],
                "period": rec["period"],
                "window": rec["window"],
                "text": rec["text"],
                "operation": g["operation"],
                "spacy_tokens": " ".join(g["spacy"]),
                "stanza_tokens": " ".join(g["stanza"]),
                "category": _classify_unaligned_group(g["spacy"], g["stanza"]),
            })

        extract_rows.append({
            "extract_id": rec["extract_id"],
            "filename": rec["filename"],
            "title": rec["title"],
            "reference_year": rec["reference_year"],
            "period": rec["period"],
            "window": rec["window"],
            "characters": rec["characters"],
            "spacy_tokens_all": len(sp_all),
            "stanza_tokens_all": len(st_all),
            "aligned_all": len(al_all),
            "pos_agr_all_pct": np.mean([r["spacy_pos"] == r["stanza_pos"] for r in al_all]) * 100 if al_all else np.nan,
            "lemma_ci_all_pct": np.mean([r["spacy_lemma"].casefold() == r["stanza_lemma"].casefold() for r in al_all]) * 100 if al_all else np.nan,
            "spacy_tokens_nopunct": len(sp_nop),
            "stanza_tokens_nopunct": len(st_nop),
            "aligned_nopunct": len(al_nop),
            "unaligned_groups_nopunct": len(un_nop),
            "coverage_spacy_nopunct_pct": len(al_nop) / len(sp_nop) * 100 if sp_nop else np.nan,
            "pos_agr_nopunct_pct": np.mean([r["spacy_pos"] == r["stanza_pos"] for r in al_nop]) * 100 if al_nop else np.nan,
            "lemma_exact_nopunct_pct": np.mean([r["spacy_lemma"] == r["stanza_lemma"] for r in al_nop]) * 100 if al_nop else np.nan,
            "lemma_ci_nopunct_pct": np.mean([r["spacy_lemma"].casefold() == r["stanza_lemma"].casefold() for r in al_nop]) * 100 if al_nop else np.nan,
        })

    ext_df = pd.DataFrame(extract_rows)
    ext_df.to_csv(out_dir / "e2_by_extract.csv", index=False, encoding="utf-8")

    al_df = pd.DataFrame(all_aligned_nop)
    overall = pd.DataFrame([{
        "extracts": len(ext_df),
        "novels": ext_df["filename"].nunique(),
        "total_chars": int(ext_df["characters"].sum()),
        "spacy_tokens_nopunct": int(ext_df["spacy_tokens_nopunct"].sum()),
        "stanza_tokens_nopunct": int(ext_df["stanza_tokens_nopunct"].sum()),
        "aligned_tokens_nopunct": len(al_df),
        "unaligned_groups_nopunct": len(all_unaligned),
        "coverage_spacy_nopunct_pct": len(al_df) / ext_df["spacy_tokens_nopunct"].sum() * 100,
        "micro_pos_agr_all_pct": (ext_df["pos_agr_all_pct"] * ext_df["aligned_all"]).sum() / ext_df["aligned_all"].sum(),
        "micro_lemma_ci_all_pct": (ext_df["lemma_ci_all_pct"] * ext_df["aligned_all"]).sum() / ext_df["aligned_all"].sum(),
        "micro_pos_agr_nopunct_pct": al_df["pos_match"].mean() * 100,
        "micro_lemma_exact_nopunct_pct": al_df["lemma_exact_match"].mean() * 100,
        "micro_lemma_ci_nopunct_pct": al_df["lemma_ci_match"].mean() * 100,
        "macro_pos_agr_nopunct_pct": ext_df["pos_agr_nopunct_pct"].mean(),
        "macro_lemma_ci_nopunct_pct": ext_df["lemma_ci_nopunct_pct"].mean(),
    }])
    overall.to_csv(out_dir / "e2_overall_summary.csv", index=False, encoding="utf-8")

    # Per periodo e per finestra
    per_period = []
    for period, grp in al_df.groupby("period", sort=True):
        ext_p = ext_df[ext_df["period"] == period]
        per_period.append({
            "period": period,
            "novels": ext_p["filename"].nunique(),
            "aligned_nopunct": len(grp),
            "coverage_spacy_nopunct_pct": len(grp) / ext_p["spacy_tokens_nopunct"].sum() * 100,
            "pos_agr_nopunct_pct": grp["pos_match"].mean() * 100,
            "lemma_exact_nopunct_pct": grp["lemma_exact_match"].mean() * 100,
            "lemma_ci_nopunct_pct": grp["lemma_ci_match"].mean() * 100,
        })
    pd.DataFrame(per_period).to_csv(out_dir / "e2_by_period.csv", index=False, encoding="utf-8")

    ext_df.groupby("window")[
        ["coverage_spacy_nopunct_pct", "pos_agr_nopunct_pct", "lemma_exact_nopunct_pct", "lemma_ci_nopunct_pct"]
    ].mean().reset_index().to_csv(out_dir / "e2_by_window.csv", index=False, encoding="utf-8")

    # Per categoria UPOS (raggruppato per stanza_pos e spacy_pos)
    upos_rows = []
    for pos_tag, grp in al_df.groupby("stanza_pos"):
        upos_rows.append({
            "stanza_pos": pos_tag,
            "aligned_tokens": len(grp),
            "share_pct": len(grp) / len(al_df) * 100,
            "pos_agreement_pct": grp["pos_match"].mean() * 100,
            "lemma_exact_agreement_pct": grp["lemma_exact_match"].mean() * 100,
            "lemma_ci_agreement_pct": grp["lemma_ci_match"].mean() * 100,
        })
    pd.DataFrame(upos_rows).sort_values("aligned_tokens", ascending=False).to_csv(
        out_dir / "e2_by_upos.csv", index=False, encoding="utf-8"
    )

    pos_conf = (
        al_df[~al_df["pos_match"]]
        .groupby(["spacy_pos", "stanza_pos"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    pos_conf.to_csv(out_dir / "e2_pos_confusion_top.csv", index=False, encoding="utf-8")

    div_df = pd.DataFrame(all_divergences)
    div_tax = (
        div_df["divergence_category"]
        .value_counts()
        .rename_axis("divergence_category")
        .reset_index(name="count")
    )
    div_tax["share_pct"] = div_tax["count"] / len(div_df) * 100
    div_tax.to_csv(out_dir / "e2_divergence_taxonomy.csv", index=False, encoding="utf-8")

    un_df = pd.DataFrame(all_unaligned)
    un_tax = un_df["category"].value_counts().rename_axis("unaligned_category").reset_index(name="groups")
    un_tax["share_pct"] = un_tax["groups"] / len(un_df) * 100
    un_tax.to_csv(out_dir / "e2_unaligned_taxonomy.csv", index=False, encoding="utf-8")

    # E3: analisi di sensibilita' sulle 6 configurazioni di armonizzazione applicate ai 140 estratti
    e3_rows = []
    for cfg_name, kwargs_fn in (
        ("0_raw_no_norm", None),
        ("1_punct_v1", "punct_v1"),
        ("2_prep_v1_corpus_policy", dict(extended_preps=False, punct_v2=False, pos_guard_single=False)),
        ("3_punct_v2_prep_v1", dict(extended_preps=False, punct_v2=True, pos_guard_single=False)),
        ("4_prep_v2_no_pos_guard", dict(extended_preps=True, punct_v2=True, pos_guard_single=False)),
        ("5_prep_v2_pos_guard", dict(extended_preps=True, punct_v2=True, pos_guard_single=True)),
    ):
        agg_sp, agg_st = Counter(), Counter()
        novel_sp: dict[str, Counter] = {}
        novel_st: dict[str, Counter] = {}
        for rec in extracts:
            fn = rec["filename"]
            if kwargs_fn is None:
                sp_c, _ = lemma_counts_spacy_raw(rec["spacy_toks"])
                st_c, _ = lemma_counts_stanza_raw(rec["stanza_toks"])
            elif kwargs_fn == "punct_v1":
                sp_r, _ = lemma_counts_spacy_raw(rec["spacy_toks"])
                st_r, _ = lemma_counts_stanza_raw(rec["stanza_toks"])
                sp_c, st_c = normalize_counter(sp_r), normalize_counter(st_r)
            else:
                sp_c = counter_v2(rec["spacy_toks"], "spaCy", **kwargs_fn)
                st_c = counter_v2(rec["stanza_toks"], "Stanza", **kwargs_fn)
            agg_sp.update(sp_c)
            agg_st.update(st_c)
            novel_sp.setdefault(fn, Counter()).update(sp_c)
            novel_st.setdefault(fn, Counter()).update(st_c)
        nov_metrics = pd.DataFrame([distribution_metrics_extended(novel_sp[fn], novel_st[fn]) for fn in novel_sp])
        agg_m = distribution_metrics_extended(agg_sp, agg_st)
        e3_rows.append({
            "config": cfg_name,
            "spacy_total": sum(agg_sp.values()),
            "stanza_total": sum(agg_st.values()),
            "token_diff": sum(agg_st.values()) - sum(agg_sp.values()),
            "token_diff_pct": (sum(agg_st.values()) - sum(agg_sp.values())) / sum(agg_sp.values()) * 100,
            "novel_mean_spearman": nov_metrics["spearman_rho"].mean(),
            "novel_mean_spearman_shared": nov_metrics["spearman_shared"].mean(),
            "novel_mean_js_distance": nov_metrics["js_distance"].mean(),
            "novel_mean_top20_det_jaccard": nov_metrics["top20_det_jaccard"].mean(),
            "agg_spearman": agg_m["spearman_rho"],
            "agg_spearman_shared": agg_m["spearman_shared"],
            "agg_js_distance": agg_m["js_distance"],
            "agg_top20_det_jaccard": agg_m["top20_det_jaccard"],
            "agg_union_vocab": agg_m["union_vocabulary"],
            "agg_shared_vocab": agg_m["shared_vocabulary"],
        })
    pd.DataFrame(e3_rows).to_csv(out_dir / "e3_harmonization_sensitivity.csv", index=False, encoding="utf-8")

    # E4: preparazione template Gold Standard stratificato (360 item: 140 accordi, 140 divergenze, 80 non-allineati)
    rng = np.random.RandomState(42)

    def _snippet(txt: str, tok_surface: str) -> str:
        m = re.search(r"(?<!\w)" + re.escape(tok_surface) + r"(?!\w)", txt)
        if not m:
            return txt[:220].replace("\n", " ")
        return txt[max(0, m.start() - 90):min(len(txt), m.end() + 90)].replace("\n", " ")

    agree_pool = al_df[al_df["pos_match"] & al_df["lemma_ci_match"]]
    div_pool = al_df[~(al_df["pos_match"] & al_df["lemma_ci_match"])]
    s1 = agree_pool.sample(n=min(140, len(agree_pool)), random_state=42)
    s2 = div_pool.sample(n=min(140, len(div_pool)), random_state=42)
    s3 = un_df.sample(n=min(80, len(un_df)), random_state=42)

    gs_rows = []
    for stratum, sub, is_un in (("aligned_agreement", s1, False), ("aligned_divergence", s2, False), ("unaligned_mwt", s3, True)):
        double_idx = set(rng.choice(len(sub), size=max(1, round(0.2 * len(sub))), replace=False))
        for local_i, row in enumerate(sub.itertuples()):
            surf = row.spacy_tokens if is_un else row.token
            gs_rows.append({
                "stratum": stratum,
                "double_annotation": local_i in double_idx,
                "filename": row.filename,
                "title": row.title,
                "reference_year": row.reference_year,
                "period": row.period,
                "window": row.window,
                "context_snippet": _snippet(row.text, surf.split()[0] if surf else ""),
                "target_surface": surf,
                "spacy_pos": "" if is_un else row.spacy_pos,
                "spacy_lemma": "" if is_un else row.spacy_lemma,
                "stanza_pos": "" if is_un else row.stanza_pos,
                "stanza_lemma": row.stanza_tokens if is_un else row.stanza_lemma,
                "gold_pos": "",
                "gold_lemma": "",
                "ambiguity_flag": "",
                "annotator_1_notes": "",
                "annotator_2_pos": "",
                "annotator_2_lemma": "",
            })
    gs_df = pd.DataFrame(gs_rows).reset_index(drop=True)
    gs_df.insert(0, "item_id", [f"GS_{i+1:03d}" for i in range(len(gs_df))])
    gs_df.to_csv(ann_dir / "gold_standard_template.csv", index=False, encoding="utf-8")

    (ann_dir / "gold_standard_guidelines.md").write_text(
        "# Protocollo di Annotazione Gold Standard (E4)\n\n"
        "- **Riferimento:** schema Universal Dependencies Italian (UD-ISDT) per UPOS e lemmatizzazione citazionale.\n"
        "- **Strati:** 140 accordi allineati (`aligned_agreement`), 140 divergenze allineate (`aligned_divergence`), "
        "80 gruppi MWT/tokenizzazione (`unaligned_mwt`).\n"
        "- **Criteri:**\n"
        "  1. Verbi: forma all'infinito (`essere`, `fare`, `andare`, anche per forme arcaiche/apocopate `frugar -> frugare`, `soglia -> solere`).\n"
        "  2. Aggettivi e nomi flessi: maschile singolare (`candide -> candido`, `antiquarii -> antiquario`).\n"
        "  3. Participi con funzione aggettivale/nominale nel contesto: annotare `ADJ`/`NOUN` e indicare `ambiguity_flag=participle_adj` se convenzione dipendente.\n"
        "  4. Preposizioni articolate: annotare nella colonna `gold_lemma` la forma scomposta `prep+art` (es. `di+la`, `con+il`).\n"
        "  5. Parole straniere: `gold_pos=X` (o POS d'origine con `ambiguity_flag=foreign`).\n"
        "  6. Doppia annotazione: le righe con `double_annotation=True` (20%, 72 casi) vanno annotate indipendentemente in `annotator_2_*` per calcolare Cohen's kappa.\n",
        encoding="utf-8",
    )


def run_all(project_dir: Path) -> None:
    paths = Paths(project_dir)
    out_dir = project_dir / "results" / "experiments"
    data_exp_dir = project_dir / "data" / "experiments"
    ann_dir = project_dir / "data" / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_metadata(paths)
    filenames = metadata["filename"].tolist()
    xml_index = index_level1_xml(paths, filenames)
    texts, _ = load_or_extract_texts(paths, filenames, xml_index, force=False)
    catalog = ensure_catalog(paths, metadata, texts)
    corpus_df = build_corpus_df(texts, catalog)

    LOG.info("--- Benchmark D1 (spaCy component disable) ---")
    d1 = run_d1_benchmark(project_dir, corpus_df, out_dir)
    print("\n[D1 Benchmark]\n", d1.to_string(index=False))

    provider = ModelProvider(int(corpus_df["text"].str.len().max()), download=False)
    models = provider.get()

    LOG.info("--- Esperimento E1 (post-hoc corpus + XML inline + campione controllato) ---")
    e1_info = run_e1_posthoc_and_xml_audit(paths, metadata, corpus_df, xml_index, out_dir, models)
    print("\n[E1 XML inline word splits]", e1_info["xml_inline_word_splits"])

    LOG.info("--- Esperimenti E2 + E3 + template E4 ---")
    run_e2_e3_stratified_and_e4(paths, corpus_df, data_exp_dir, out_dir, ann_dir, models)
    LOG.info("Esperimenti completati. Output in %s", out_dir)
