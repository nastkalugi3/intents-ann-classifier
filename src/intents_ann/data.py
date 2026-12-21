"""Loading and cleaning the Russian university intents dataset (Kaggle)."""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

KAGGLE_SLUG = "constantinwerner/qa-intents-dataset-university-domain"
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lower-case, replace 'ё' with 'е' and collapse whitespace.

    The dataset is mostly lower-case already; 'ё/е' and spacing are the only
    noisy variations worth removing before embedding and deduplication.
    """
    return _SPACES.sub(" ", str(text).lower().replace("ё", "е")).strip()


def load_split(path: str | Path) -> pd.DataFrame:
    """Read one TSV split (``text<TAB>label``, no header).

    ``QUOTE_NONE`` matters: some questions contain quote characters, and the
    default CSV quoting would silently glue several lines together.
    """
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "label"], quoting=csv.QUOTE_NONE)
    df = df.dropna().astype({"text": str, "label": str})
    df["text"] = df["text"].map(normalize_text)
    return df[df["text"] != ""].reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact (text, label) duplicates.

    Duplicates add nothing to a nearest-neighbour index but would get extra
    votes in top-k voting. Texts with *different* labels are kept: they are real
    ambiguity in the data and the classifier has to live with it.
    """
    before = len(df)
    out = df.drop_duplicates(["text", "label"]).reset_index(drop=True)
    logger.info("deduplicate: %d -> %d rows", before, len(out))
    return out


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, test)``: cleaned, train deduplicated, test kept as is."""
    data_dir = Path(data_dir)
    train = deduplicate(load_split(data_dir / "dataset_train.tsv"))
    test = load_split(data_dir / "dataset_test.tsv")
    unknown = set(test["label"]) - set(train["label"])
    if unknown:
        raise ValueError(f"test has labels absent from train: {sorted(unknown)}")
    return train, test


def overlapping_classes(train: pd.DataFrame, min_share: float = 0.3) -> pd.DataFrame:
    """Find pairs of classes that share many identical training texts.

    For classes A and B, ``share`` = |texts(A) & texts(B)| / min(|A|, |B|).
    A high share means the two intents cannot be told apart from the text alone
    (label noise or a copy-paste error in the dataset), so no classifier can
    separate them; such classes are reported separately in the evaluation.
    """
    sets = train.groupby("label")["text"].agg(set)
    rows = []
    labels = sets.index.tolist()
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            inter = len(sets[a] & sets[b])
            if inter:
                share = inter / min(len(sets[a]), len(sets[b]))
                if share >= min_share:
                    rows.append({"class_a": a, "class_b": b, "shared_texts": inter, "share": share})
    return pd.DataFrame(rows, columns=["class_a", "class_b", "shared_texts", "share"])
