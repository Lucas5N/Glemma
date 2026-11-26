#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "results" / "experiments"
EXP_FIG = EXP_DIR / "figures"
REP_FIG = ROOT / "report" / "figures"
EXP_FIG.mkdir(parents=True, exist_ok=True)
REP_FIG.mkdir(parents=True, exist_ok=True)

SAPIENZA_RED = "#822433"
SAPIENZA_ROSE = "#C06C78"
SAPIENZA_SLATE = "#4A4A4A"

sns.set_theme(style="whitegrid")


def fig_upos() -> None:
    df = pd.read_csv(EXP_DIR / "e2_by_upos.csv")
    main = df[df["aligned_tokens"] >= 150].copy()
    long = main.melt(
        id_vars=["stanza_pos", "aligned_tokens"],
        value_vars=["pos_agreement_pct", "lemma_ci_agreement_pct"],
        var_name="metric",
        value_name="pct",
    )
    long["metric"] = long["metric"].map({
        "pos_agreement_pct": "Accordo POS (%)",
        "lemma_ci_agreement_pct": "Accordo Lemma case-insensitive (%)",
    })
    order = main.sort_values("lemma_ci_agreement_pct")["stanza_pos"].tolist()
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    sns.barplot(
        data=long,
        y="stanza_pos",
        x="pct",
        hue="metric",
        order=order,
        palette=[SAPIENZA_SLATE, SAPIENZA_RED],
        ax=ax,
    )
    ax.set(
        xlabel="Accordo spaCy / Stanza (%)",
        ylabel="Categoria grammaticale (UPOS Stanza)",
        xlim=(0, 104),
        title="E2: Accordo per categoria grammaticale su 45.204 token non-PUNCT",
    )
    ax.legend(title="", loc="lower left")
    fig.savefig(EXP_FIG / "fig_e2_upos_agreement.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_diachronic_and_unaligned() -> None:
    per = pd.read_csv(EXP_DIR / "e2_by_period.csv")
    un = pd.read_csv(EXP_DIR / "e2_unaligned_taxonomy.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))

    per_long = per.melt(
        id_vars=["period"],
        value_vars=["pos_agr_nopunct_pct", "lemma_ci_nopunct_pct", "coverage_spacy_nopunct_pct"],
        var_name="metric",
        value_name="pct",
    )
    per_long["metric"] = per_long["metric"].map({
        "pos_agr_nopunct_pct": "POS agreement",
        "lemma_ci_nopunct_pct": "Lemma CI agreement",
        "coverage_spacy_nopunct_pct": "Copertura allineamento",
    })
    sns.lineplot(
        data=per_long,
        x="period",
        y="pct",
        hue="metric",
        marker="o",
        palette=[SAPIENZA_RED, SAPIENZA_SLATE, SAPIENZA_ROSE],
        ax=axes[0],
    )
    axes[0].set(
        xlabel="Periodo storico corretto",
        ylabel="Percentuale (%)",
        ylim=(90, 96.5),
        title="E2: Andamento diacronico (140 estratti)",
    )
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="", fontsize=8)

    labels = {
        "articulated_or_elided_preposition": "Prep. articolate / elise",
        "enclitic_verb_mwt": "Verbi + clitico (MWT)",
        "apostrophe_or_punctuation": "Apostrofi / punteggiatura",
        "other_tokenization": "Altro",
    }
    un["label"] = un["unaligned_category"].map(lambda x: labels.get(x, x))
    sns.barplot(data=un, y="label", x="share_pct", ax=axes[1], color=SAPIENZA_RED)
    axes[1].set(
        xlabel="Quota sui 3.075 gruppi non allineati (%)",
        ylabel="",
        title="E2: Cause di divergenza di tokenizzazione",
    )
    fig.tight_layout()
    fig.savefig(EXP_FIG / "fig_e2_diachronic_and_unaligned.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e3_sensitivity() -> None:
    df = pd.read_csv(EXP_DIR / "e3_harmonization_sensitivity.csv")
    short = {
        "0_raw_no_norm": "0: Raw",
        "1_punct_v1": "1: Punct v1",
        "2_prep_v1_corpus_policy": "2: Prep v1",
        "3_punct_v2_prep_v1": "3: Punct v2",
        "4_prep_v2_no_pos_guard": "4: Prep v2",
        "5_prep_v2_pos_guard": "5: Prep v2+POS",
    }
    df["label"] = df["config"].map(lambda x: short.get(x, x))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1))
    sns.barplot(data=df, x="label", y="token_diff_pct", ax=axes[0], color=SAPIENZA_RED)
    axes[0].set(
        xlabel="",
        ylabel="Differenza occorrenze Stanza - spaCy (%)",
        title="E3: Riduzione dello scarto quantitativo",
    )
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].plot(
        df["label"],
        df["novel_mean_spearman"],
        marker="o",
        color=SAPIENZA_RED,
        linewidth=2,
        label="Spearman medio per romanzo (unione)",
    )
    axes[1].plot(
        df["label"],
        df["novel_mean_js_distance"],
        marker="s",
        color=SAPIENZA_SLATE,
        linewidth=2,
        label="Distanza JS media per romanzo",
    )
    axes[1].set(xlabel="", ylabel="Valore metrica", title="E3: Convergenza distribuzionale")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP_FIG / "fig_e3_harmonization_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_upos()
    fig_diachronic_and_unaligned()
    fig_e3_sensitivity()
    for p in sorted((ROOT / "results" / "figures").glob("*.png")):
        shutil.copy2(p, REP_FIG / p.name)
    for p in sorted(EXP_FIG.glob("*.png")):
        shutil.copy2(p, REP_FIG / p.name)
    print("Figure pronte in report/figures/:", sorted(x.name for x in REP_FIG.glob("*.png")))


if __name__ == "__main__":
    main()
