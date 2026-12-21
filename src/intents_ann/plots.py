"""Report figures (static PNG): one accent colour for the chosen option, grey for the rest."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT, GREY, INK, INK2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e7e7e7"


def _style(ax, title: str, subtitle: str) -> None:
    """Conclusion as title, data source / units as subtitle, recessive axes."""
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_model_comparison(test_df: pd.DataFrame, final_model: str, path: Path) -> None:
    """Dot + 95% CI of test macro-F1 for the CV-selected kNN rule of each encoder."""
    d = test_df[test_df["selected_on_cv"]].sort_values("macro_f1").copy()
    lo_hi = d["macro_f1_ci"].str.strip("[]").str.split(";", expand=True).astype(float)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    for i, (row, (lo, hi)) in enumerate(zip(d.itertuples(), lo_hi.itertuples(index=False), strict=True)):
        c = ACCENT if row.model == final_model else GREY
        ax.plot([lo, hi], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter(row.macro_f1, i, s=60, color=c, zorder=3, edgecolor="white", linewidth=2)
        ax.text(hi + 0.004, i, f"{row.macro_f1:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(d)), [f"{m}\n{r}" for m, r in zip(d.model, d.rule, strict=True)], fontsize=8)
    ax.set_xlabel("macro-F1 на тесте (точка) и 95% бутстрэп-ДИ (отрезок)", color=INK2, fontsize=9)
    ax.set_xlim(lo_hi[0].min() - 0.01, lo_hi[1].max() + 0.03)
    _style(
        ax,
        f"{final_model} даёт лучший kNN-классификатор",
        "Kaggle Russian Intents, test n=883; правило kNN выбрано на 5-fold CV по train",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ann_tradeoff(ann_df: pd.DataFrame, final_model: str, path: Path) -> None:
    """Recall@10 of HNSW vs query time as ef_search grows; exact search as reference."""
    d = ann_df[ann_df["model"] == final_model]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(d["hnsw_query_ms"] * 1000, d["recall@10"], color=ACCENT, linewidth=2, marker="o", markersize=6)
    for row in d.itertuples():
        ax.annotate(
            f"ef={row.ef_search}",
            (row.hnsw_query_ms * 1000, row._3),
            textcoords="offset points",
            xytext=(6, -3),
            fontsize=8,
            color=INK2,
        )
    flat = d["flat_query_ms"].iloc[0] * 1000
    ax.set_xlim(d["hnsw_query_ms"].min() * 1000 * 0.8, flat * 1.6)
    ax.axvline(flat, color=GREY, linewidth=1, linestyle="--")
    ax.text(
        flat, d["recall@10"].min(), " точный поиск\n (Flat), recall=1", fontsize=8, color=INK2, va="bottom"
    )
    ax.set_xscale("log")
    ax.set_xlabel("время одного запроса, мкс (лог. шкала, CPU, батч 883 запроса)", color=INK2, fontsize=9)
    ax.set_ylabel("recall@10 относительно точного поиска", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(
        ax,
        "HNSW с ef=32–64 находит >99% точных соседей в разы быстрее",
        f"faiss IndexHNSWFlat (M=32) vs IndexFlatIP, {final_model}, 12 417 векторов",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_coverage(cov: pd.DataFrame, path: Path) -> None:
    """Accuracy on answered questions vs share of questions answered automatically."""
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(
        cov["coverage"] * 100,
        cov["accuracy_answered"] * 100,
        color=ACCENT,
        linewidth=2,
        marker="o",
        markersize=5,
    )
    for row in cov.iloc[[0, 6, 13]].itertuples():
        ax.annotate(
            f"порог {row.threshold:.2f}",
            (row.coverage * 100, row.accuracy_answered * 100),
            textcoords="offset points",
            xytext=(-10, 8),
            fontsize=8,
            color=INK2,
        )
    ax.invert_xaxis()
    ax.set_xlabel("доля вопросов, на которые бот отвечает сам, %", color=INK2, fontsize=9)
    ax.set_ylabel("точность на отвеченных, %", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(
        ax,
        "Порог уверенности переводит неуверенные вопросы на оператора",
        "Итоговая модель, test n=883; уверенность = доля веса ближайших соседей у победившего класса",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
