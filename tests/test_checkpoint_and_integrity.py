from __future__ import annotations

import argparse
import json
from pathlib import Path

from glemma.checkpoint import (
    analysis_config,
    checkpoint_invalid_reason,
    config_hash_of,
    load_checkpoint,
    logic_fingerprint,
    reconcile_checkpoint,
)
from glemma.config import CHECKPOINT_SCHEMA, Context, Paths, sha256_file
from glemma.sample import ensure_review_files


def test_logic_fingerprint_matches_legacy_baseline_hash() -> None:
    # Garantisce che la modularizzazione non invalidi i 70 checkpoint esistenti su disco
    assert len(logic_fingerprint()) == 64
    cfg_hash = config_hash_of(analysis_config())
    if all(v != "unknown" for v in analysis_config()["versions"].values()):
        assert cfg_hash == "a7a70a2e6d8481de2e654bf0ec5b42ba2e03f744ccd27fa0658c98241119e42a"


def test_checkpoint_validation_and_reconcile(tmp_path: Path) -> None:
    ckpt = tmp_path / "freq.jsonl"
    text_hashes = {"D1": "h1", "D2": "h2"}
    cfg_hash = "cfg1"
    valid_rec = {
        "schema": CHECKPOINT_SCHEMA,
        "config_hash": cfg_hash,
        "text_sha256": "h1",
        "filename": "D1",
        "status": "ok",
        "spacy_freq": {"casa": 2},
        "stanza_freq": {"casa": 2},
        "spacy_total": 2,
        "stanza_total": 2,
        "spacy_distinct": 1,
        "stanza_distinct": 1,
    }
    bool_rec = {**valid_rec, "filename": "D2", "text_sha256": "h2", "spacy_freq": {"a": True}, "spacy_total": 1}
    bad_total = {**valid_rec, "filename": "D2", "text_sha256": "h2", "spacy_total": 99}
    legacy = {"filename": "D2", "status": "ok"}

    assert checkpoint_invalid_reason(valid_rec, text_hashes, cfg_hash) is None
    assert checkpoint_invalid_reason(bool_rec, text_hashes, cfg_hash) == "frequenze_non_valide"
    assert checkpoint_invalid_reason(bad_total, text_hashes, cfg_hash) == "totali_incoerenti"
    assert "legacy" in (checkpoint_invalid_reason(legacy, text_hashes, cfg_hash) or "")

    ckpt.write_text(
        json.dumps(valid_rec) + "\n"
        + "{corrotto\n"
        + json.dumps(bad_total) + "\n"
        + json.dumps(valid_rec) + "\n",  # duplicato
        encoding="utf-8",
    )
    loaded, info = load_checkpoint(ckpt, text_hashes, cfg_hash)
    assert list(loaded) == ["D1"]
    assert info["needs_rewrite"] is True
    assert info["discarded"]["json_non_valido (riga troncata?)"] == 1
    assert info["discarded"]["totali_incoerenti"] == 1
    assert info["discarded"]["duplicato"] == 1

    reconcile_checkpoint(ckpt, loaded, info)
    backups = list(tmp_path.glob("freq.partial_backup_*.jsonl"))
    assert len(backups) == 1
    reloaded, info2 = load_checkpoint(ckpt, text_hashes, cfg_hash)
    assert list(reloaded) == ["D1"] and info2["needs_rewrite"] is False


def test_ensure_review_files_never_overwrites(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    paths.ensure_dirs()
    paths.review_full_csv.write_text("protected_full\n", encoding="utf-8")
    paths.review_sample_csv.write_text("protected_sample\n", encoding="utf-8")
    h1_before = sha256_file(paths.review_full_csv)
    h2_before = sha256_file(paths.review_sample_csv)

    import pandas as pd

    ctx = Context(paths=paths, args=argparse.Namespace())
    status = ensure_review_files(ctx, pd.DataFrame([{"a": 1}]), pd.DataFrame([{"a": 2}]))
    assert status["lemma_divergences_manual_review.csv"].startswith("preservato")
    assert status["lemma_review_sample_30.csv"].startswith("preservato")
    assert sha256_file(paths.review_full_csv) == h1_before
    assert sha256_file(paths.review_sample_csv) == h2_before
