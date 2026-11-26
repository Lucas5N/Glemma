from __future__ import annotations

import warnings
from collections import Counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr


def distribution_metrics(spacy_counts: Counter, stanza_counts: Counter) -> dict[str, float]:
    """Spearman sulle frequenze assolute (vocabolario unito, zeri inclusi), top-20 Jaccard, JS (base 2)."""
    vocabulary = sorted(set(spacy_counts) | set(stanza_counts))
    sv = np.array([spacy_counts.get(l, 0) for l in vocabulary], dtype=float)
    tv = np.array([stanza_counts.get(l, 0) for l in vocabulary], dtype=float)
    nan = float("nan")
    rho = p_value = js = nan
    if len(vocabulary) >= 2 and sv.sum() > 0 and tv.sum() > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = spearmanr(sv, tv)
            rho, p_value = float(result[0]), float(result[1])
        js = float(jensenshannon(sv / sv.sum(), tv / tv.sum(), base=2))
    top_sp = {l for l, _ in spacy_counts.most_common(20)}
    top_st = {l for l, _ in stanza_counts.most_common(20)}
    union = top_sp | top_st
    return {
        "spearman_rho": rho,
        "spearman_p": p_value,
        "top20_shared": len(top_sp & top_st),
        "top20_jaccard": len(top_sp & top_st) / len(union) if union else nan,
        "js_distance": js,
        "js_divergence": js ** 2 if not np.isnan(js) else nan,
    }


def _topk_tie_bounds(counts: Counter, k: int) -> tuple[set[str], set[str], set[str]]:
    """Top-k deterministico (lexicografico sui pareggi) + insieme minimo (strictly > cutoff) e massimo (>= cutoff)."""
    if not counts or k <= 0:
        return set(), set(), set()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    det = {w for w, _ in ordered[:k]}
    if len(ordered) <= k:
        return det, det, det
    cutoff = ordered[k - 1][1]
    strict = {w for w, c in ordered if c > cutoff}
    inclusive = {w for w, c in ordered if c >= cutoff}
    return det, strict, inclusive


def distribution_metrics_extended(
    spacy_counts: Counter,
    stanza_counts: Counter,
    k: int = 20,
) -> dict[str, float]:
    """Metriche estese (v2/esperimenti): aggiunge Spearman su vocabolario condiviso, overlap e tie sensitivity."""
    base = distribution_metrics(spacy_counts, stanza_counts)
    shared = sorted(set(spacy_counts) & set(stanza_counts))
    nan = float("nan")
    shared_rho = nan
    if len(shared) >= 2:
        sv_sh = np.array([spacy_counts[l] for l in shared], dtype=float)
        tv_sh = np.array([stanza_counts[l] for l in shared], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = spearmanr(sv_sh, tv_sh)
            shared_rho = float(res[0])

    sp_det, sp_strict, sp_incl = _topk_tie_bounds(spacy_counts, k)
    st_det, st_strict, st_incl = _topk_tie_bounds(stanza_counts, k)
    u_det = sp_det | st_det
    vocab_union = set(spacy_counts) | set(stanza_counts)
    min_vocab = min(len(spacy_counts), len(stanza_counts))

    return {
        **base,
        "shared_vocabulary": len(shared),
        "union_vocabulary": len(vocab_union),
        "vocab_jaccard": len(shared) / len(vocab_union) if vocab_union else nan,
        "vocab_overlap_coeff": len(shared) / min_vocab if min_vocab else nan,
        "spearman_shared": shared_rho,
        f"top{k}_det_jaccard": len(sp_det & st_det) / len(u_det) if u_det else nan,
        f"top{k}_tie_affected": float((sp_strict != sp_incl) or (st_strict != st_incl)),
    }


def lemma_comparison_table(spacy_counts: Counter, stanza_counts: Counter) -> pd.DataFrame:
    vocabulary = sorted(set(spacy_counts) | set(stanza_counts))
    df = pd.DataFrame({
        "lemma": vocabulary,
        "spacy_frequency": [spacy_counts.get(l, 0) for l in vocabulary],
        "stanza_frequency": [stanza_counts.get(l, 0) for l in vocabulary],
    })
    df["frequency_difference"] = df["stanza_frequency"] - df["spacy_frequency"]
    return df.sort_values("frequency_difference", key=lambda s: s.abs(), ascending=False, kind="stable").reset_index(
        drop=True
    )


def _freq_result(doc: Any, sp: Counter, st: Counter) -> dict[str, Any]:
    return {
        "filename": doc.filename,
        "title": doc.title,
        "reference_year": doc.reference_year,
        "spacy_counts": sp,
        "stanza_counts": st,
        "spacy_total": sum(sp.values()),
        "stanza_total": sum(st.values()),
        "spacy_vocabulary": len(sp),
        "stanza_vocabulary": len(st),
    }


def metrics_frame(
    results: Sequence[dict[str, Any]],
    count_key: tuple[str, str] = ("spacy_counts", "stanza_counts"),
) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append({
            "filename": result.get("filename", ""),
            "title": result["title"],
            "reference_year": result["reference_year"],
            **distribution_metrics(result[count_key[0]], result[count_key[1]]),
        })
    return pd.DataFrame(rows)
