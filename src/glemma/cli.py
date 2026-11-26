from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from glemma.checkpoint import corpus_wide_metrics, run_full_corpus
from glemma.config import (
    EXPECTED_CHARACTERS,
    EXPECTED_DOCUMENTS,
    EXPECTED_WORDS,
    REFERENCE_REVIEW,
    REFERENCE_SAMPLE,
    Context,
    CorpusExpectations,
    LOG,
    Paths,
    ValidationError,
    sha256_file,
    sha256_text,
)
from glemma.corpus import (
    build_corpus_df,
    ensure_catalog,
    extraction_diagnostics,
    index_level1_xml,
    load_or_extract_texts,
    read_metadata,
    run_mandatory_checks,
)
from glemma.harmonization import preposition_harmonization, sample_frequency_analysis
from glemma.nlp import ModelProvider
from glemma.reporting import finalize, make_figures, write_csv
from glemma.sample import (
    SampleDoc,
    build_context_df,
    build_review_frames,
    build_sample,
    classify_aligned,
    classify_divergence,
    compare_sample,
    ensure_review_files,
    pilot_summary,
    summarize_manual_review,
)


def _need(ctx: Context, *keys: str) -> None:
    missing = [k for k in keys if k not in ctx.data]
    if missing:
        raise RuntimeError(f"prerequisiti non disponibili: {missing}")


def stage_corpus(ctx: Context) -> None:
    paths = ctx.paths
    exp = ctx.expectations
    metadata = read_metadata(paths, exp)
    filenames = metadata["filename"].tolist()
    try:
        xml_index: Optional[dict[str, Path]] = index_level1_xml(paths, filenames)
    except ValidationError as exc:
        if not paths.texts_jsonl.exists():
            raise
        LOG.warning("XML non utilizzabili (%s): si procede con corpus_texts.jsonl", exc)
        xml_index = None
    texts, source = load_or_extract_texts(paths, filenames, xml_index, ctx.args.reextract, exp)
    catalog = ensure_catalog(paths, metadata, texts, ctx)
    corpus = build_corpus_df(texts, catalog)
    run_mandatory_checks(corpus, exp)
    corpus["text_sha256"] = [sha256_text(t) for t in corpus["text"]]
    ctx.data.update(
        metadata=metadata,
        xml_index=xml_index,
        catalog_df=catalog,
        corpus_df=corpus,
        text_hashes=dict(zip(corpus["filename"], corpus["text_sha256"])),
        texts_source=source,
    )
    if exp.documents is not None:
        ctx.checks.check("corpus.documents", EXPECTED_DOCUMENTS, {"observed": len(corpus)}, 0)
    if exp.characters is not None:
        ctx.checks.check("corpus.characters", EXPECTED_CHARACTERS, {"observed": int(corpus["characters"].sum())}, 0)
    if exp.words is not None:
        ctx.checks.check("corpus.words", EXPECTED_WORDS, {"observed": int(corpus["words"].sum())}, 0)
    if ctx.provider is None:
        ctx.provider = ModelProvider(int(corpus["text"].str.len().max()), ctx.args.download_models)
    LOG.info(
        "Corpus pronto (%s): %d romanzi, %s caratteri, %s parole",
        source,
        len(corpus),
        f"{int(corpus['characters'].sum()):,}",
        f"{int(corpus['words'].sum()):,}",
    )


def stage_extraction_diagnostics(ctx: Context) -> None:
    _need(ctx, "corpus_df", "catalog_df")
    extraction_diagnostics(ctx)


def stage_models(ctx: Context) -> None:
    _need(ctx, "corpus_df")
    models = ctx.provider.get()
    ctx.data["model_versions"] = models.versions


def stage_sample_annotations(ctx: Context) -> None:
    _need(ctx, "corpus_df", "catalog_df")
    docs, pilot = build_sample(ctx)
    ctx.data["sample_docs"], ctx.data["pilot_doc"] = docs, pilot
    ctx.data["model_versions"] = ctx.provider.get().versions
    LOG.info("Campione: %s", "; ".join(f"{d.title} ({d.reference_year})" for d in docs))


def stage_sample_comparison(ctx: Context) -> None:
    _need(ctx, "sample_docs", "corpus_df")
    docs: list[SampleDoc] = ctx.data["sample_docs"]
    tables = ctx.paths.tables_dir
    comparison = compare_sample(docs)
    ctx.data["sample_comparison"] = comparison

    by_doc = comparison.by_document.copy()
    for column in ("pos_agreement", "lemma_agreement", "lemma_casefold_agreement"):
        by_doc[column + "_pct"] = (by_doc[column] * 100).round(2)
    write_csv(by_doc, tables / "sample_comparison_by_document.csv", ctx)
    write_csv(comparison.aggregate, tables / "sample_comparison_aggregate.csv", ctx)
    write_csv(comparison.all_aligned, tables / "sample_aligned_tokens.csv", ctx)
    write_csv(comparison.tokenization, tables / "sample_tokenization_divergences.csv", ctx)

    agg = comparison.aggregate.set_index("metric")
    for key, label in (
        ("pos_agreement_pct", "pos"),
        ("lemma_exact_agreement_pct", "lemma_exact"),
        ("lemma_casefold_agreement_pct", "lemma_casefold"),
    ):
        ctx.checks.check(
            f"sample.{key}",
            REFERENCE_SAMPLE[key],
            {"micro": agg.loc[label, "micro_pct"], "macro": agg.loc[label, "macro_pct"]},
            0.006,
            "accordo tra modelli (non accuracy)",
        )
    ctx.checks.check(
        "sample.unaligned_groups",
        REFERENCE_SAMPLE["unaligned_groups"],
        {"observed": float(len(comparison.tokenization))},
        0,
        "divergenze di tokenizzazione",
    )

    classified = classify_aligned(comparison.all_aligned)
    write_csv(
        pd.DataFrame([{
            "aligned_tokens": len(classified),
            "pos_agreement_pct": (~classified["pos_disagreement"]).mean() * 100 if len(classified) else float("nan"),
            "pos_disagreements": int(classified["pos_disagreement"].sum()),
            "lemma_exact_disagreements": int(classified["lemma_disagreement"].sum()),
            "case_only_differences": int(classified["case_only"].sum()),
            "substantive_lemma_differences": int(classified["substantive_lemma_difference"].sum()),
            "pos_and_lemma_disagreements": int((classified["pos_disagreement"] & classified["lemma_disagreement"]).sum()),
        }]),
        tables / "sample_divergence_classification.csv",
        ctx,
    )
    detail = ["title", "reference_year", "token", "spacy_pos", "stanza_pos", "spacy_lemma", "stanza_lemma"]
    write_csv(classified.loc[classified["pos_disagreement"], detail], tables / "sample_pos_disagreements.csv", ctx)
    write_csv(
        classified.loc[classified["lemma_disagreement"], detail + ["case_only"]],
        tables / "sample_lemma_disagreements.csv",
        ctx,
    )

    pilot = ctx.data.get("pilot_doc")
    if pilot is not None:
        pilot_df, pilot_pos = pilot_summary(pilot)
        write_csv(pilot_df, tables / "pilot_document_summary.csv", ctx)
        write_csv(pilot_pos, tables / "pilot_pos_distribution.csv", ctx)

    context_df = build_context_df(docs, comparison.comparisons)
    ctx.data["context_df"] = context_df
    context_out = context_df.copy()
    context_out["preliminary_category"] = context_out.apply(classify_divergence, axis=1) if len(context_out) else ""
    write_csv(context_out, tables / "sample_lemma_divergences_context.csv", ctx)
    by_document = (
        context_df.groupby(["title", "reference_year"]).size()
        .reset_index(name="substantive_lemma_differences")
        .sort_values("reference_year")
    )
    write_csv(by_document, tables / "sample_divergences_by_document.csv", ctx)

    texts = dict(zip(ctx.data["corpus_df"]["filename"], ctx.data["corpus_df"]["text"]))
    frames = build_review_frames(context_df, texts)
    write_csv(frames["lemma_pairs"], tables / "sample_lemma_divergence_pairs.csv", ctx)
    write_csv(frames["priority"].drop(columns=["filename"]), tables / "sample_lemma_divergence_priority.csv", ctx)
    ctx.data["review_file_status"] = ensure_review_files(ctx, frames["full"], frames["sample"])

    if ctx.paths.review_sample_csv.exists():
        summary = summarize_manual_review(ctx.paths.review_sample_csv)
        ctx.data["review_summary"] = summary
        write_csv(summary, tables / "manual_review_summary.csv", ctx)
        counts = dict(zip(summary["judgment"], summary["count"]))
        for judgment, expected in REFERENCE_REVIEW.items():
            ctx.checks.check(
                f"review.{judgment}",
                expected,
                {"file": float(counts.get(judgment, 0))},
                0,
                "revisione manuale (campione di 30, non rappresentativo)",
            )


def stage_sample_frequencies(ctx: Context) -> None:
    _need(ctx, "sample_docs")
    ctx.data["sample_freq"] = sample_frequency_analysis(ctx, ctx.data["sample_docs"])


def stage_prepositions(ctx: Context) -> None:
    _need(ctx, "sample_docs", "sample_freq")
    ctx.data["harmonization"] = preposition_harmonization(ctx, ctx.data["sample_docs"], ctx.data["sample_freq"])


def stage_full_corpus(ctx: Context) -> None:
    _need(ctx, "corpus_df", "text_hashes")
    records = run_full_corpus(ctx)
    ctx.data["full_records"] = records
    corpus_wide_metrics(ctx, records)

    report_df = ctx.data.get("run_report_df")
    failed_docs = report_df[report_df["status"] == "errore"]["filename"].tolist() if report_df is not None else []
    if failed_docs:
        raise RuntimeError(
            f"{len(failed_docs)} romanzi hanno fallito l'elaborazione con errore "
            f"(vedi full_corpus_run_report.csv): {failed_docs}"
        )

    missing = len(ctx.data["corpus_df"]) - len(records)
    if missing > 0:
        if not ctx.args.max_docs:
            raise RuntimeError(
                f"{missing} romanzi senza frequenze valide (vedi full_corpus_run_report.csv); "
                "rilanciare lo script per riprendere dal checkpoint"
            )
        LOG.info(
            "Esecuzione parziale completata (--max-docs=%d): %d/%d romanzi elaborati, %d rimasti in attesa.",
            ctx.args.max_docs,
            len(records),
            len(ctx.data["corpus_df"]),
            missing,
        )


def stage_figures(ctx: Context) -> None:
    make_figures(ctx)


def run_stage(ctx: Context, name: str, func: Callable[[Context], None], fatal: bool = False) -> bool:
    started = time.perf_counter()
    LOG.info("=== Fase: %s ===", name)
    status, error = "ok", ""
    try:
        func(ctx)
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        status, error = "errore", f"{type(exc).__name__}: {exc}"
        LOG.error("Fase '%s' fallita: %s", name, error)
        LOG.debug("%s", traceback.format_exc())
        if fatal:
            ctx.stage_log.append(
                {"stage": name, "status": status, "error": error, "seconds": round(time.perf_counter() - started, 1)}
            )
            raise
    ctx.stage_log.append(
        {"stage": name, "status": status, "error": error, "seconds": round(time.perf_counter() - started, 1)}
    )
    return status == "ok"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLemma: confronto spaCy/Stanza su ELTeC-ita (pipeline completa).")
    parser.add_argument("--project-dir", help="radice del progetto (default: cartella superiore a src/)")
    parser.add_argument("--output-dir", help="directory alternativa per risultati/tabelle/figure (default: <project>/results)")
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="rigenera i testi dagli XML e li confronta con corpus_texts.jsonl",
    )
    parser.add_argument("--skip-sample", action="store_true", help="salta le analisi sul campione di 6 romanzi")
    parser.add_argument("--skip-full-corpus", action="store_true", help="salta le frequenze sull'intero corpus")
    parser.add_argument("--skip-figures", action="store_true", help="non genera i grafici")
    parser.add_argument(
        "--max-docs",
        type=int,
        default=0,
        help="elabora al massimo N romanzi nuovi dell'intero corpus (riprendibile)",
    )
    parser.add_argument("--download-models", action="store_true", help="scarica il modello Stanza se assente")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    if argv is None:
        raw_args = sys.argv[1:]
        cleaned_args = []
        skip_next = False
        for arg in raw_args:
            if skip_next:
                skip_next = False
                continue
            if arg in ("-f", "--f"):
                skip_next = True
                continue
            if arg.startswith(("-f=", "--f=")):
                continue
            cleaned_args.append(arg)
        args, unknown = parser.parse_known_args(cleaned_args)
        if unknown:
            parser.error(f"argomenti non riconosciuti: {' '.join(unknown)}")
        return args
    return parser.parse_args(argv)


def configure_logging(paths: Paths, level: str) -> None:
    LOG.setLevel(logging.DEBUG)
    LOG.handlers.clear()
    LOG.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    LOG.addHandler(console)
    paths.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(paths.log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    LOG.addHandler(file_handler)


def _resolve_root(project_dir: Optional[str]) -> Path:
    if project_dir:
        return Path(project_dir).resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "corpus_source").exists() or (candidate / "data").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if cwd.name in ("src", "notebooks"):
        return cwd.parent
    return cwd


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    expectations: Optional[CorpusExpectations] = None,
    provider: Optional[object] = None,
) -> int:
    args = parse_args(argv)
    root = _resolve_root(args.project_dir)
    out_root = Path(args.output_dir).resolve() if args.output_dir else None
    paths = Paths(root=root, output_root=out_root)
    paths.ensure_dirs()
    configure_logging(paths, args.log_level)
    ctx = Context(paths=paths, args=args, expectations=expectations or CorpusExpectations())
    if provider is not None:
        ctx.provider = provider
    LOG.info("GLemma - radice del progetto: %s", root)
    protected_before = {p.name: (sha256_file(p) if p.exists() else None) for p in paths.protected_files}

    try:
        run_stage(ctx, "corpus: caricamento, estrazione, catalogo, controlli", stage_corpus, fatal=True)
        run_stage(ctx, "corpus: diagnostica dell'estrazione", stage_extraction_diagnostics)
        if args.download_models:
            run_stage(ctx, "modelli: download/caricamento", stage_models)
        if not args.skip_sample:
            if run_stage(ctx, "campione: annotazione spaCy/Stanza", stage_sample_annotations):
                run_stage(ctx, "campione: confronto, divergenze, revisione manuale", stage_sample_comparison)
                if run_stage(ctx, "campione: frequenze lessicali e metriche", stage_sample_frequencies):
                    run_stage(ctx, "campione: preposizioni articolate e armonizzazione", stage_prepositions)
        if not args.skip_full_corpus:
            run_stage(ctx, "corpus intero: frequenze armonizzate e metriche", stage_full_corpus)
        if not args.skip_figures:
            run_stage(ctx, "grafici", stage_figures)
    except KeyboardInterrupt:
        LOG.warning("Interrotto dall'utente: il checkpoint e' intatto, rilanciare per riprendere.")
        return 130
    except Exception:
        LOG.error("Pipeline interrotta da un errore fatale (vedi sopra).")
        return 1
    finally:
        if "corpus_df" in ctx.data:
            try:
                finalize(ctx, protected_before)
            except Exception as exc:
                LOG.error("Finalizzazione non completata: %r", exc)

    failed = [s["stage"] for s in ctx.stage_log if s["status"] != "ok"]
    if failed:
        LOG.error("Fasi con errori: %s", failed)
        return 1
    LOG.info("Pipeline completata senza errori.")
    return 0
