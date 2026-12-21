"""Run all experiments and write tables/figures to ``reports/``.

Protocol (fixed before looking at test results):
  * model / decision-rule selection: 5-fold StratifiedGroupKFold on train,
    groups = text, so a validation question never appears in its training fold;
  * primary metric: macro-F1 (many small classes), accuracy reported alongside;
  * test is used once per model, with the configuration chosen on CV;
  * test metrics come with 95% bootstrap CIs and are also reported on the
    subset of test questions that do not occur verbatim in train ("unseen").

Usage:  python scripts/run_experiments.py
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intents_ann.classifier import class_scores  # noqa: E402
from intents_ann.data import load_dataset, overlapping_classes  # noqa: E402
from intents_ann.embeddings import ENCODERS, cached_encode  # noqa: E402
from intents_ann.evaluation import bootstrap_ci, coverage_curve, metrics  # noqa: E402
from intents_ann.index import VectorIndex, recall_at_k  # noqa: E402

SEED = 42
K_MAX = 50
REPORTS = ROOT / "reports"
CACHE = ROOT / "artifacts" / "embeddings"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("experiments")
# sklearn>=1.10 warns that C is renamed to alpha; C keeps the script working on older versions
warnings.filterwarnings("ignore", category=FutureWarning)

# Decision rules compared on CV: (strategy, k, temperature)
GRID = (
    [("top1", 1, None)]
    + [("vote", k, None) for k in (3, 5, 10, 20)]
    + [("weighted", k, t) for k, t in product((5, 10, 20, 50), (0.01, 0.02, 0.05, 0.1))]
)


def rule_name(strategy: str, k: int, t: float | None) -> str:
    """Readable id of a decision rule."""
    return strategy if strategy == "top1" else f"{strategy}_k{k}" + (f"_T{t}" if t else "")


def tfidf_vectors(train_texts, other_texts):
    """Char n-gram TF-IDF (L2-normalised): the non-neural baseline encoder."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    return vec.fit_transform(train_texts), vec.transform(other_texts)


def sparse_topk(query, base, k):
    """Exact top-k cosine search for sparse L2-normalised matrices."""
    sims = (query @ base.T).toarray()
    ids = np.argsort(-sims, axis=1)[:, :k]
    return np.take_along_axis(sims, ids, 1), ids


def dense_search(train_emb, query_emb, kind="hnsw", ef=64, k=K_MAX):
    """Build an index on ``train_emb`` and query it."""
    index = VectorIndex(train_emb.shape[1], kind=kind, ef_search=ef)
    index.add(train_emb)
    return index.search(query_emb, k)


def centroid_predict(train_emb, train_y, query_emb, n_classes):
    """Nearest class centroid (one prototype vector per intent)."""
    cent = np.zeros((n_classes, train_emb.shape[1]), dtype=np.float32)
    np.add.at(cent, train_y, train_emb)
    cent /= np.linalg.norm(cent, axis=1, keepdims=True).clip(min=1e-12)
    return (query_emb @ cent.T).argmax(1)


def evaluate_rules(sims, ids, train_y, y_true, n_classes):
    """Score every rule of GRID on one (sims, ids) search result."""
    rows = []
    for s, k, t in GRID:
        pred = class_scores(sims, ids, train_y, n_classes, s, k, t or 0.05).argmax(1)
        rows.append({"rule": rule_name(s, k, t), **metrics(y_true, pred)})
    return rows


def main() -> None:
    """Entry point."""
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    train, test = load_dataset(ROOT / "data")
    classes, y = np.unique(train["label"], return_inverse=True)
    y_test = np.searchsorted(classes, test["label"])
    n_cls = len(classes)
    seen = test["text"].isin(set(train["text"])).to_numpy()
    # classes whose training texts are copies of each other (found on train only)
    overlap = overlapping_classes(train)
    overlap.round(3).to_csv(REPORTS / "overlapping_classes.csv", index=False)
    defective = sorted(set(overlap["class_a"]) | set(overlap["class_b"]))
    clean = ~test["label"].isin(defective).to_numpy()
    log.info("defective classes: %s; test rows outside them: %d", defective, clean.sum())
    log.info(
        "train %d, test %d (seen in train: %.1f%%), classes %d",
        len(train),
        len(test),
        100 * seen.mean(),
        n_cls,
    )

    # ---------- embeddings for every encoder (cached on disk) ----------
    emb, enc_time = {}, {}
    for name, spec in ENCODERS.items():
        t0 = time.perf_counter()
        emb[name] = (
            cached_encode(spec, train["text"].tolist(), CACHE),
            cached_encode(spec, test["text"].tolist(), CACHE),
        )
        enc_time[name] = time.perf_counter() - t0

    # ---------- 1. cross-validation on train ----------
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y, groups=train["text"]))
    cv_rows = []
    for f, (tr, va) in enumerate(folds):
        log.info("fold %d", f)
        # TF-IDF baseline + majority baseline
        a, b = tfidf_vectors(train["text"].iloc[tr], train["text"].iloc[va])
        sims, ids = sparse_topk(b, a, K_MAX)
        for r in evaluate_rules(sims, ids, y[tr], y[va], n_cls):
            cv_rows.append({"model": "tfidf-char", "fold": f, **r})
        major = np.bincount(y[tr]).argmax()
        cv_rows.append(
            {
                "model": "majority",
                "fold": f,
                "rule": "most_frequent",
                **metrics(y[va], np.full(len(va), major)),
            }
        )
        for name, (e_tr, _) in emb.items():
            sims, ids = dense_search(e_tr[tr], e_tr[va])
            for r in evaluate_rules(sims, ids, y[tr], y[va], n_cls):
                cv_rows.append({"model": name, "fold": f, **r})
            pred = centroid_predict(e_tr[tr], y[tr], e_tr[va], n_cls)
            cv_rows.append({"model": name, "fold": f, "rule": "centroid", **metrics(y[va], pred)})
            lr = LogisticRegression(C=10, max_iter=300).fit(e_tr[tr], y[tr])
            cv_rows.append(
                {"model": name, "fold": f, "rule": "logreg (not kNN)", **metrics(y[va], lr.predict(e_tr[va]))}
            )
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS / "cv_folds.csv", index=False)
    cv_sum = cv_df.groupby(["model", "rule"])[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(4)
    cv_sum.columns = ["_".join(c) for c in cv_sum.columns]
    cv_sum = cv_sum.reset_index().sort_values("macro_f1_mean", ascending=False)
    cv_sum.to_csv(REPORTS / "cv_summary.csv", index=False)

    # best kNN rule per model, selected on CV only
    knn_only = cv_sum[~cv_sum["rule"].isin(["centroid", "logreg (not kNN)", "most_frequent"])]
    best_rule = knn_only.groupby("model").first()["rule"].to_dict()
    log.info("best rules on CV: %s", best_rule)

    # ---------- 2. test evaluation (once per model) ----------
    def rule_params(rule: str):
        for s, k, t in GRID:
            if rule_name(s, k, t) == rule:
                return s, k, t or 0.05
        raise KeyError(rule)

    test_rows, preds = [], {}
    a, b = tfidf_vectors(train["text"], test["text"])
    searches = {"tfidf-char": sparse_topk(b, a, K_MAX)}
    for name, (e_tr, e_te) in emb.items():
        searches[name] = dense_search(e_tr, e_te)
    for name, (sims, ids) in searches.items():
        for rule in ("top1", best_rule[name]):
            s, k, t = rule_params(rule)
            proba = class_scores(sims, ids, y, n_cls, s, k, t)
            pred = proba.argmax(1)
            preds[(name, rule)] = (pred, proba.max(1))
            ci = bootstrap_ci(y_test, pred)
            m, mu = metrics(y_test, pred), metrics(y_test[~seen], pred[~seen])
            test_rows.append(
                {
                    "model": name,
                    "rule": rule,
                    "selected_on_cv": rule == best_rule[name],
                    "macro_f1": m["macro_f1"],
                    "macro_f1_ci": ci["macro_f1"],
                    "accuracy": m["accuracy"],
                    "accuracy_ci": ci["accuracy"],
                    "accuracy_unseen": mu["accuracy"],
                    "macro_f1_unseen": mu["macro_f1"],
                    **{f"{k}_clean": v for k, v in metrics(y_test[clean], pred[clean]).items()},
                }
            )
    for name, (e_tr, e_te) in emb.items():
        pred = centroid_predict(e_tr, y, e_te, n_cls)
        lr = LogisticRegression(C=10, max_iter=300).fit(e_tr, y)
        for rule, p in (("centroid", pred), ("logreg (not kNN)", lr.predict(e_te))):
            ci, m, mu = bootstrap_ci(y_test, p), metrics(y_test, p), metrics(y_test[~seen], p[~seen])
            test_rows.append(
                {
                    "model": name,
                    "rule": rule,
                    "selected_on_cv": False,
                    "macro_f1": m["macro_f1"],
                    "macro_f1_ci": ci["macro_f1"],
                    "accuracy": m["accuracy"],
                    "accuracy_ci": ci["accuracy"],
                    "accuracy_unseen": mu["accuracy"],
                    "macro_f1_unseen": mu["macro_f1"],
                    **{f"{k}_clean": v for k, v in metrics(y_test[clean], p[clean]).items()},
                }
            )
    major = np.full(len(test), np.bincount(y).argmax())
    test_rows.append(
        {
            "model": "majority",
            "rule": "most_frequent",
            "selected_on_cv": False,
            **metrics(y_test, major),
            "accuracy_unseen": metrics(y_test[~seen], major[~seen])["accuracy"],
        }
    )
    test_df = pd.DataFrame(test_rows)
    for c in ("macro_f1_ci", "accuracy_ci"):
        test_df[c] = test_df[c].map(lambda v: f"[{v[0]:.3f}; {v[1]:.3f}]" if isinstance(v, tuple) else "")
    test_df.round(4).to_csv(REPORTS / "test_results.csv", index=False)

    # final model = best CV macro-F1 among dense kNN models
    dense_cv = knn_only[knn_only["model"].isin(ENCODERS)]
    final_model = dense_cv.iloc[0]["model"]
    final_rule = best_rule[final_model]
    log.info("final: %s + %s", final_model, final_rule)

    # ---------- 3. ANN vs exact search ----------
    ann_rows = []
    for name, (e_tr, e_te) in emb.items():
        flat = VectorIndex(e_tr.shape[1], kind="flat")
        flat.add(e_tr)
        t0 = time.perf_counter()
        for _ in range(3):
            ex_s50, ex_i50 = flat.search(e_te, K_MAX)
        t_flat = (time.perf_counter() - t0) / 3 / len(e_te)
        ex_i = ex_i50[:, :10]
        index = VectorIndex(e_tr.shape[1], kind="hnsw")
        t0 = time.perf_counter()
        index.add(e_tr)
        t_build = time.perf_counter() - t0
        s, k, t = rule_params(best_rule[name])
        ex_pred = class_scores(ex_s50, ex_i50, y, n_cls, s, k, t).argmax(1)
        for ef in (10, 16, 32, 64, 128):
            index.set_ef_search(ef)
            t0 = time.perf_counter()
            for _ in range(3):
                ap_s, ap_i = index.search(e_te, K_MAX)
            t_q = (time.perf_counter() - t0) / 3 / len(e_te)
            ap_pred = class_scores(ap_s, ap_i, y, n_cls, s, k, t).argmax(1)
            ann_rows.append(
                {
                    "model": name,
                    "ef_search": ef,
                    "recall@10": recall_at_k(ap_i[:, :10], ex_i),
                    "pred_agreement_with_exact": float((ap_pred == ex_pred).mean()),
                    "hnsw_query_ms": 1000 * t_q,
                    "flat_query_ms": 1000 * t_flat,
                    "hnsw_build_s": t_build,
                    "dim": e_tr.shape[1],
                }
            )
    pd.DataFrame(ann_rows).round(5).to_csv(REPORTS / "ann_vs_exact.csv", index=False)

    # ---------- 4. error analysis & confidence for the final model ----------
    pred, conf = preds[(final_model, final_rule)]
    err = test.assign(
        pred=classes[pred],
        confidence=conf,
        correct=pred == y_test,
        seen=seen,
        defective_class=~clean,
        n_words=test["text"].str.split().str.len(),
    )
    err.to_csv(REPORTS / "test_predictions_final.csv", index=False)
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f1, sup = precision_recall_fscore_support(y_test, pred, labels=np.arange(n_cls), zero_division=0)
    per_cls = pd.DataFrame(
        {
            "label": classes,
            "precision": p,
            "recall": r,
            "f1": f1,
            "support_test": sup,
            "n_train": np.bincount(y, minlength=n_cls),
        }
    )
    per_cls[per_cls.support_test > 0].sort_values("f1").round(3).to_csv(
        REPORTS / "per_class_final.csv", index=False
    )
    pairs = (
        err[~err.correct]
        .groupby(["label", "pred"])
        .size()
        .sort_values(ascending=False)
        .rename("count")
        .reset_index()
    )
    pairs.to_csv(REPORTS / "confusion_pairs_final.csv", index=False)
    err["len_bin"] = pd.cut(err.n_words, [0, 2, 4, 6, 100], labels=["1-2", "3-4", "5-6", "7+"])
    seg = pd.concat(
        [
            err.groupby("seen")["correct"].agg(["mean", "size"]).rename(lambda v: f"seen={v}"),
            err.groupby("defective_class")["correct"]
            .agg(["mean", "size"])
            .rename(lambda v: f"defective_class={v}"),
            err.groupby("len_bin", observed=True)["correct"]
            .agg(["mean", "size"])
            .rename(lambda v: f"words {v}"),
        ]
    ).rename(columns={"mean": "accuracy", "size": "n"})
    seg.round(3).to_csv(REPORTS / "segments_final.csv")
    cov = pd.DataFrame(coverage_curve(conf, err.correct.to_numpy(), np.round(np.arange(0.3, 1.0, 0.05), 2)))
    cov.round(4).to_csv(REPORTS / "coverage_final.csv", index=False)
    pd.Series({"final_model": final_model, "final_rule": final_rule}).to_json(
        REPORTS / "final_choice.json", force_ascii=False
    )
    log.info("done")


if __name__ == "__main__":
    main()
