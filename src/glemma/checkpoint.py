from __future__ import annotations

import ast
import inspect
import json
import textwrap
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
from tqdm.auto import tqdm

from glemma.config import (
    ANALYSIS_VERSION,
    ARTICLES,
    CHECKPOINT_SCHEMA,
    PREPOSITIONS,
    SPACY_MODEL,
    STANZA_LANG,
    STANZA_PROCESSORS,
    SURFACE_TO_CANONICAL,
    Context,
    LOG,
    append_jsonl_record,
    backup_file,
    require,
    rewrite_jsonl_atomic,
    sha256_text,
)
from glemma.harmonization import (
    _add_valid_lemma,
    corpus_spacy_counter,
    corpus_stanza_counter,
    normalize_lemma_punctuation,
)
from glemma.metrics import distribution_metrics
from glemma.nlp import Models, _word_span, annotate_spacy, annotate_stanza, runtime_versions
from glemma.reporting import write_csv


def logic_fingerprint() -> str:
    """Impronta dell'AST (senza commenti/docstring) delle funzioni che determinano i conteggi."""
    parts = []
    for func in (
        normalize_lemma_punctuation,
        _add_valid_lemma,
        corpus_spacy_counter,
        corpus_stanza_counter,
        annotate_spacy,
        annotate_stanza,
        _word_span,
    ):
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                    first = node.body[0]
                    if (
                        isinstance(first, ast.Expr)
                        and isinstance(first.value, ast.Constant)
                        and isinstance(first.value.value, str)
                    ):
                        node.body = node.body[1:] or [ast.Pass()]
            parts.append(ast.dump(tree))
        except (OSError, TypeError, SyntaxError):
            parts.append(f"{func.__name__}:source-unavailable")
    return sha256_text("\n".join(parts))


def analysis_config() -> dict[str, Any]:
    return {
        "analysis_version": ANALYSIS_VERSION,
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "spacy_model": SPACY_MODEL,
        "stanza_lang": STANZA_LANG,
        "stanza_processors": STANZA_PROCESSORS,
        "versions": runtime_versions(),
        "surface_to_canonical": SURFACE_TO_CANONICAL,
        "prepositions": sorted(PREPOSITIONS),
        "articles": sorted(ARTICLES),
        "logic_fingerprint": logic_fingerprint(),
    }


def config_hash_of(config: dict[str, Any]) -> str:
    return sha256_text(json.dumps(config, sort_keys=True, ensure_ascii=False))


def checkpoint_invalid_reason(record: Any, text_hashes: dict[str, str], cfg_hash: str) -> Optional[str]:
    if not isinstance(record, dict):
        return "formato_non_valido"
    if record.get("status") != "ok":
        return "status_non_ok"
    if record.get("schema") != CHECKPOINT_SCHEMA:
        return "schema_assente_o_diverso (record legacy: testo/configurazione non verificabili)"
    filename = record.get("filename")
    if filename not in text_hashes:
        return "filename_sconosciuto"
    if record.get("text_sha256") != text_hashes[filename]:
        return "testo_diverso"
    if record.get("config_hash") != cfg_hash:
        return "configurazione_diversa"
    sp, st = record.get("spacy_freq"), record.get("stanza_freq")
    if not isinstance(sp, dict) or not isinstance(st, dict) or not sp or not st:
        return "frequenze_mancanti"
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in list(sp.values()) + list(st.values())):
        return "frequenze_non_valide"
    if record.get("spacy_total") != sum(sp.values()) or record.get("stanza_total") != sum(st.values()):
        return "totali_incoerenti"
    if record.get("spacy_distinct") != len(sp) or record.get("stanza_distinct") != len(st):
        return "vocabolari_incoerenti"
    return None


def load_checkpoint(path: Path, text_hashes: dict[str, str], cfg_hash: str) -> tuple[dict[str, dict], dict[str, Any]]:
    valid: dict[str, dict] = {}
    reasons: Counter = Counter()
    lines = 0
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                lines += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    reasons["json_non_valido (riga troncata?)"] += 1
                    continue
                reason = checkpoint_invalid_reason(record, text_hashes, cfg_hash)
                if reason:
                    reasons[reason] += 1
                    continue
                if record["filename"] in valid:
                    reasons["duplicato"] += 1
                valid[record["filename"]] = record
    return valid, {
        "lines": lines,
        "valid": len(valid),
        "discarded": dict(reasons),
        "needs_rewrite": bool(reasons),
    }


def reconcile_checkpoint(path: Path, valid: dict[str, dict], info: dict[str, Any]) -> None:
    if not path.exists() or not info["needs_rewrite"]:
        return
    backup = backup_file(path, "partial_backup")
    LOG.warning(
        "Checkpoint %s: %d righe, %d valide, scartate %s. Copia di backup: %s; rigenero il resto.",
        path.name,
        info["lines"],
        info["valid"],
        info["discarded"],
        backup.name,
    )
    rewrite_jsonl_atomic(path, list(valid.values()))


def process_document(models: Models, row: Any, cfg_hash: str, text_hash: str) -> dict[str, Any]:
    start = time.perf_counter()
    spacy_freq = corpus_spacy_counter(annotate_spacy(models.spacy_nlp, row.text))
    stanza_freq = corpus_stanza_counter(annotate_stanza(models.stanza_nlp, row.text))
    require(bool(spacy_freq) and bool(stanza_freq), "frequenze vuote")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "config_hash": cfg_hash,
        "text_sha256": text_hash,
        "filename": row.filename,
        "title": row.title,
        "reference_year": int(row.reference_year),
        "characters": int(row.characters),
        "words": int(row.words),
        "spacy_freq": dict(spacy_freq),
        "stanza_freq": dict(stanza_freq),
        "spacy_total": sum(spacy_freq.values()),
        "stanza_total": sum(stanza_freq.values()),
        "spacy_distinct": len(spacy_freq),
        "stanza_distinct": len(stanza_freq),
        "status": "ok",
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "processed_at": datetime.now().isoformat(timespec="seconds"),
    }


def run_full_corpus(ctx: Context) -> dict[str, dict]:
    paths, corpus = ctx.paths, ctx.data["corpus_df"]
    config = analysis_config()
    cfg_hash = config_hash_of(config)
    if "unknown" in config["versions"].values():
        LOG.warning("Versioni di spaCy/Stanza/modello non rilevabili: l'hash di configurazione e' meno restrittivo")
    ctx.data["analysis_config"], ctx.data["config_hash"] = config, cfg_hash
    text_hashes: dict[str, str] = ctx.data["text_hashes"]

    valid, info = load_checkpoint(paths.frequencies_jsonl, text_hashes, cfg_hash)
    reconcile_checkpoint(paths.frequencies_jsonl, valid, info)
    ctx.data["checkpoint_info"] = info

    doc_status: dict[str, dict[str, Any]] = {}
    for row in corpus.itertuples():
        if row.filename in valid:
            doc_status[row.filename] = {
                "filename": row.filename,
                "title": row.title,
                "status": "checkpoint_valido",
                "seconds": 0.0,
                "error": "",
            }
        else:
            doc_status[row.filename] = {
                "filename": row.filename,
                "title": row.title,
                "status": "in_attesa",
                "seconds": 0.0,
                "error": "",
            }

    pending = [row for row in corpus.itertuples() if row.filename not in valid]
    total_pending = len(pending)
    to_process = pending[:ctx.args.max_docs] if (ctx.args.max_docs and ctx.args.max_docs > 0) else pending

    LOG.info(
        "Frequenze intero corpus: %d romanzi gia' validi da checkpoint, %d da elaborare in questo run (%d in sospeso)",
        len(valid),
        len(to_process),
        total_pending,
    )

    if to_process:
        models = ctx.provider.get()
        if not paths.frequencies_jsonl.exists():
            paths.frequencies_jsonl.parent.mkdir(parents=True, exist_ok=True)
            paths.frequencies_jsonl.touch()
        for row in tqdm(to_process, desc="Elaborazione corpus", unit="romanzo"):
            started = time.perf_counter()
            try:
                record = process_document(models, row, cfg_hash, text_hashes[row.filename])
                append_jsonl_record(paths.frequencies_jsonl, record)
                valid[row.filename] = record
                doc_status[row.filename] = {
                    "filename": row.filename,
                    "title": row.title,
                    "status": "elaborato",
                    "seconds": round(time.perf_counter() - started, 1),
                    "error": "",
                }
            except Exception as exc:
                LOG.error("Errore su %s: %r", row.filename, exc)
                LOG.debug("%s", traceback.format_exc())
                doc_status[row.filename] = {
                    "filename": row.filename,
                    "title": row.title,
                    "status": "errore",
                    "seconds": round(time.perf_counter() - started, 1),
                    "error": repr(exc),
                }

    report_df = pd.DataFrame([doc_status[row.filename] for row in corpus.itertuples()])
    write_csv(report_df, paths.tables_dir / "full_corpus_run_report.csv", ctx)
    ctx.data["run_report_df"] = report_df
    return {row.filename: valid[row.filename] for row in corpus.itertuples() if row.filename in valid}


def corpus_wide_metrics(ctx: Context, records: dict[str, dict]) -> None:
    corpus: pd.DataFrame = ctx.data["corpus_df"]
    tables = ctx.paths.tables_dir
    rows, agg_sp, agg_st = [], Counter(), Counter()
    for row in corpus.itertuples():
        record = records.get(row.filename)
        if record is None:
            continue
        sp, st = Counter(record["spacy_freq"]), Counter(record["stanza_freq"])
        agg_sp.update(sp)
        agg_st.update(st)
        rows.append({
            "filename": row.filename,
            "title": row.title,
            "author": row.author,
            "reference_year": row.reference_year,
            "time_slot": row.time_slot,
            "spacy_total": record["spacy_total"],
            "stanza_total": record["stanza_total"],
            "total_difference": record["stanza_total"] - record["spacy_total"],
            "spacy_distinct": record["spacy_distinct"],
            "stanza_distinct": record["stanza_distinct"],
            **distribution_metrics(sp, st),
        })
    if not rows:
        LOG.warning("Nessun romanzo elaborato: metriche sull'intero corpus non calcolate")
        return
    by_novel = pd.DataFrame(rows)
    ctx.data["corpus_metrics"] = by_novel
    write_csv(by_novel, tables / "corpus_metrics_by_novel.csv", ctx)

    metric_cols = ["spearman_rho", "top20_jaccard", "js_distance", "js_divergence", "total_difference"]
    summary = by_novel[metric_cols].agg(["count", "mean", "median", "std", "min", "max"]).T.reset_index()
    summary = summary.rename(columns={"index": "metric"})
    summary["complete_corpus"] = len(rows) == len(corpus)
    write_csv(summary, tables / "corpus_metrics_summary.csv", ctx)
    write_csv(
        by_novel.groupby("time_slot")[metric_cols].mean().reset_index(),
        tables / "corpus_metrics_by_time_slot.csv",
        ctx,
    )

    vocabulary = sorted(set(agg_sp) | set(agg_st))
    aggregate = pd.DataFrame({
        "lemma": vocabulary,
        "spacy_frequency": [agg_sp.get(l, 0) for l in vocabulary],
        "stanza_frequency": [agg_st.get(l, 0) for l in vocabulary],
    })
    aggregate["frequency_difference"] = aggregate["stanza_frequency"] - aggregate["spacy_frequency"]
    aggregate["spacy_per_million"] = aggregate["spacy_frequency"] / max(sum(agg_sp.values()), 1) * 1e6
    aggregate["stanza_per_million"] = aggregate["stanza_frequency"] / max(sum(agg_st.values()), 1) * 1e6
    aggregate = aggregate.sort_values(
        "frequency_difference", key=lambda s: s.abs(), ascending=False, kind="stable"
    ).reset_index(drop=True)
    ctx.data["aggregate_lemmas"] = aggregate
    write_csv(aggregate, ctx.paths.aggregate_csv, ctx)
    write_csv(aggregate.head(100), tables / "corpus_top_lemma_differences.csv", ctx)
    overall = {
        "novels": len(rows),
        "complete_corpus": len(rows) == len(corpus),
        "spacy_total": sum(agg_sp.values()),
        "stanza_total": sum(agg_st.values()),
        **distribution_metrics(agg_sp, agg_st),
    }
    write_csv(pd.DataFrame([overall]), tables / "corpus_metrics_aggregate.csv", ctx)
