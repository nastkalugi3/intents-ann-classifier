"""Unit tests for data cleaning, decision rules and the index (no model download)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intents_ann.classifier import class_scores  # noqa: E402
from intents_ann.data import deduplicate, load_dataset, normalize_text  # noqa: E402
from intents_ann.evaluation import bootstrap_ci, coverage_curve  # noqa: E402
from intents_ann.index import VectorIndex, recall_at_k  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def test_normalize_text():
    assert normalize_text("  Где  ЁЛКА\t") == "где елка"


def test_deduplicate_keeps_conflicting_labels():
    df = pd.DataFrame({"text": ["a", "a", "a"], "label": ["x", "x", "y"]})
    out = deduplicate(df)
    assert len(out) == 2 and set(out.label) == {"x", "y"}


@pytest.mark.skipif(not (DATA / "dataset_train.tsv").exists(), reason="dataset not downloaded")
def test_dataset_invariants():
    train, test = load_dataset(DATA)
    assert not train.duplicated(["text", "label"]).any()
    assert train["label"].nunique() == 142
    assert set(test["label"]) <= set(train["label"])
    assert len(test) == 883  # QUOTE_NONE: no lines glued together
    assert (train["text"].str.len() > 0).all()


def test_class_scores_rules():
    labels = np.array([0, 1, 1, 2])
    sims = np.array([[0.9, 0.85, 0.84]])
    ids = np.array([[0, 1, 2]])
    assert class_scores(sims, ids, labels, 3, "top1").argmax() == 0
    assert class_scores(sims, ids, labels, 3, "vote", k=3).argmax() == 1
    # tiny temperature -> nearest neighbour dominates
    assert class_scores(sims, ids, labels, 3, "weighted", k=3, temperature=0.001).argmax() == 0
    p = class_scores(sims, ids, labels, 3, "weighted", k=3)
    assert np.allclose(p.sum(1), 1)


def test_class_scores_ignores_padding():
    p = class_scores(np.array([[0.9, -1.0]]), np.array([[2, -1]]), np.array([0, 1, 2]), 3, "vote")
    assert p.argmax() == 2 and np.isclose(p.max(), 1)


def test_hnsw_matches_exact_on_small_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    exact, approx = VectorIndex(16, "flat"), VectorIndex(16, "hnsw", ef_search=128)
    exact.add(x)
    approx.add(x)
    _, e = exact.search(x[:50], 5)
    s, a = approx.search(x[:50], 5)
    assert recall_at_k(a, e) > 0.95
    assert np.allclose(s[:, 0], 1, atol=1e-5)  # a vector is its own nearest neighbour


def test_bootstrap_and_coverage():
    y = np.array([0, 1, 1, 0, 1] * 20)
    ci = bootstrap_ci(y, y, n_boot=50)
    assert ci["accuracy"] == (1.0, 1.0)
    cov = coverage_curve(np.array([0.2, 0.9]), np.array([False, True]), [0.5])
    assert cov[0]["coverage"] == 0.5 and cov[0]["accuracy_answered"] == 1.0
