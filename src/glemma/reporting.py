from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from glemma.config import ANALYSIS_VERSION, Context, LOG, _json_default, sha256_file
from glemma.nlp import runtime_versions


def _rel(path: Path, ctx: Optional[Context]) -> Path:
    if ctx is not None:
        try:
            return path.relative_to(ctx.paths.root)
        except ValueError:
            pass
    return path


def write_csv(df: pd.DataFrame, path: Path, ctx: Optional[Context] = None, **kwargs: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", **kwargs)
    LOG.info("Scritto %s (%d righe)", _rel(path, ctx), len(df))
    if ctx is not None:
        ctx.outputs.append(str(_rel(path, ctx)))
    return path


def _savefig(ctx: Context, fig: Any, name: str) -> None:
    path = ctx.paths.figures_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Scritto %s", _rel(path, ctx))
    ctx.outputs.append(str(_rel(path, ctx)))


def _figure_extraction(ctx: Context) -> None:
    cat = ctx.data["catalog_df"].copy()
    declared = pd.to_numeric(cat["declared_words"], errors="coerce")
    extracted = pd.to_numeric(cat["extracted_words"], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(extracted, bins=20, ax=axes[0], color="#4C72B0")
    axes[0].set(xlabel="Parole estratte per romanzo", ylabel="Romanzi", title="Dimensione dei romanzi")
    axes[1].scatter(declared, extracted, s=22, color="#4C72B0", alpha=0.8)
    top = float(np.nanmax([declared.max(), extracted.max()]))
    axes[1].plot([0, top], [0, top], color="grey", linestyle="--", linewidth=1, label="y = x")
    axes[1].set(xlabel="Parole dichiarate (metadati)", ylabel="Parole estratte", title="Dichiarate vs estratte")
    axes[1].legend()
    _savefig(ctx, fig, "fig_corpus_extraction.png")


def _figure_sample_agreement(ctx: Context) -> None:
    df = ctx.data["sample_comparison"].by_document
    long = df.melt(
        id_vars=["title"],
        value_vars=["pos_agreement", "lemma_agreement", "lemma_casefold_agreement"],
        var_name="metric",
        value_name="agreement",
    )
    long["agreement"] *= 100
    long["metric"] = long["metric"].map({
        "pos_agreement": "POS",
        "lemma_agreement": "Lemma (esatto)",
        "lemma_casefold_agreement": "Lemma (case-insensitive)",
    })
    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.barplot(data=long, x="title", y="agreement", hue="metric", ax=ax)
    ax.set(
        xlabel="",
        ylabel="Accordo spaCy/Stanza (%)",
        ylim=(80, 100),
        title="Accordo tra modelli sui token allineati (non e' accuracy)",
    )
    ax.tick_params(axis="x", rotation=20)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend(title="")
    _savefig(ctx, fig, "fig_sample_agreement.png")


def _figure_harmonization(ctx: Context) -> None:
    comparison = ctx.data["harmonization"]["comparisons"]["punct_normalized"]
    panels = [
        ("spearman_rho", "Spearman rho (piu' alto = meglio)"),
        ("js_distance", "Distanza Jensen-Shannon (piu' basso = meglio)"),
        ("top20_jaccard", "Jaccard top-20 (piu' alto = meglio)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (metric, title) in zip(axes, panels):
        for row in comparison.itertuples():
            before, after = getattr(row, f"{metric}_before"), getattr(row, f"{metric}_after")
            ax.plot([0, 1], [before, after], marker="o", color="#4C72B0", alpha=0.7)
        ax.set_xticks([0, 1], ["prima", "dopo armonizzazione"])
        ax.set_title(title, fontsize=10)
    _savefig(ctx, fig, "fig_harmonization_effect.png")


def _figure_manual_review(ctx: Context) -> None:
    summary = ctx.data["review_summary"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    sns.barplot(data=summary, y="judgment", x="count", ax=ax, color="#4C72B0")
    ax.set(xlabel="Divergenze (campione di 30, non rappresentativo)", ylabel="", title="Revisione manuale dei lemmi")
    _savefig(ctx, fig, "fig_manual_review.png")


def _figure_corpus_by_year(ctx: Context) -> None:
    df = ctx.data["corpus_metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (metric, label) in zip(
        axes, [("spearman_rho", "Spearman rho"), ("js_distance", "Distanza JS"), ("top20_jaccard", "Jaccard top-20")]
    ):
        sns.scatterplot(
            data=df, x="reference_year", y=metric, hue="time_slot", ax=ax, legend=(metric == "js_distance")
        )
        ax.set(xlabel="Anno di riferimento", ylabel=label)
    fig.suptitle("Accordo spaCy/Stanza sulle frequenze lessicali, per romanzo")
    _savefig(ctx, fig, "fig_corpus_metrics_by_year.png")


def _figure_corpus_distribution(ctx: Context) -> None:
    df = ctx.data["corpus_metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (metric, label) in zip(
        axes, [("spearman_rho", "Spearman rho"), ("js_distance", "Distanza JS"), ("top20_jaccard", "Jaccard top-20")]
    ):
        sns.histplot(df[metric].dropna(), bins=15, ax=ax, color="#4C72B0")
        ax.set(xlabel=label, ylabel="Romanzi")
    _savefig(ctx, fig, "fig_corpus_metrics_distribution.png")


def _figure_top_lemmas(ctx: Context) -> None:
    top = ctx.data["aggregate_lemmas"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(top["lemma"], top["frequency_difference"], color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Frequenza Stanza - frequenza spaCy (intero corpus)", title="Lemmi con la maggiore differenza")
    _savefig(ctx, fig, "fig_top_lemma_differences.png")


def make_figures(ctx: Context) -> None:
    sns.set_theme(style="whitegrid")
    jobs = [
        ("extraction", "catalog_df", _figure_extraction),
        ("sample_agreement", "sample_comparison", _figure_sample_agreement),
        ("harmonization", "harmonization", _figure_harmonization),
        ("manual_review", "review_summary", _figure_manual_review),
        ("corpus_by_year", "corpus_metrics", _figure_corpus_by_year),
        ("corpus_distribution", "corpus_metrics", _figure_corpus_distribution),
        ("top_lemmas", "aggregate_lemmas", _figure_top_lemmas),
    ]
    for name, needs, func in jobs:
        if needs not in ctx.data:
            LOG.info("Grafico '%s' saltato: dati non disponibili in questo run (%s)", name, needs)
            continue
        try:
            func(ctx)
        except Exception as exc:
            plt.close("all")
            LOG.error("Grafico '%s' non generato: %r", name, exc)


def update_manifest(ctx: Context, metadata: dict[str, Any]) -> None:
    manifest_path = ctx.paths.manifest_json
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    entry = {
        "generated_at": metadata["generated_at"],
        "script_version": metadata["script_version"],
        "python": metadata["python"],
        "versions": metadata["versions"],
        "config_hash": metadata["config_hash"],
        "texts_source": metadata["texts_source"],
        "arguments": metadata["arguments"],
        "stages": metadata["stages"],
        "outputs": metadata["outputs"],
    }
    runs = existing.get("runs", {})
    if not ctx.args.skip_sample:
        runs["latest_sample_run"] = entry
    if not ctx.args.skip_full_corpus:
        runs["latest_full_corpus_run"] = entry
    runs["latest_run"] = entry

    manifest = {
        "schema": 1,
        "updated_at": metadata["generated_at"],
        "protected_review_files_sha256": metadata["review_files"]["sha256_after"],
        "runs": runs,
        "experiments": existing.get("experiments", {}),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    LOG.info("Aggiornato %s", _rel(manifest_path, ctx))


def finalize(ctx: Context, protected_before: dict[str, Optional[str]]) -> None:
    paths = ctx.paths
    protected_after = {p.name: (sha256_file(p) if p.exists() else None) for p in paths.protected_files}
    for name, before in protected_before.items():
        if before is not None and protected_after.get(name) != before:
            LOG.error("ATTENZIONE: il file di revisione manuale %s e' stato modificato!", name)
            ctx.stage_log.append(
                {"stage": f"protezione {name}", "status": "errore", "error": "file modificato", "seconds": 0.0}
            )
        elif before is not None:
            LOG.info("Verifica integrita': %s invariato (sha256 %s...)", name, before[:12])

    checks = ctx.checks.to_frame()
    if not checks.empty:
        write_csv(checks, paths.tables_dir / "reference_validation.csv", ctx)
        LOG.info("Verifiche sui riferimenti: %s", checks["status"].value_counts().to_dict())

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script_version": ANALYSIS_VERSION,
        "python": sys.version.split()[0],
        "versions": ctx.data.get("model_versions") or runtime_versions(),
        "arguments": vars(ctx.args),
        "config_hash": ctx.data.get("config_hash"),
        "texts_source": ctx.data.get("texts_source"),
        "checkpoint": ctx.data.get("checkpoint_info"),
        "review_files": {
            "status": ctx.data.get("review_file_status"),
            "sha256_before": protected_before,
            "sha256_after": protected_after,
        },
        "stages": ctx.stage_log,
        "reference_checks": checks.to_dict(orient="records"),
        "interpretation_notes": [
            "Accordo tra modelli != accuracy: non c'e' un gold standard.",
            "Le 30 revisioni manuali non sono un campione statisticamente rappresentativo.",
            "js_distance e' la distanza di Jensen-Shannon (base 2); js_divergence = distance**2.",
            "Campione: ADP+DET di Stanza ricomposti anche tra frasi; corpus intero: solo nella stessa frase "
            "e con normalizzazione della punteggiatura dei lemmi.",
        ],
        "outputs": sorted(set(ctx.outputs)),
    }
    paths.run_metadata_json.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    LOG.info("Scritto %s", _rel(paths.run_metadata_json, ctx))
    update_manifest(ctx, metadata)
