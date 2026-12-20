import numpy as np
import pandas as pd


def _dcg_at_k(gains: np.ndarray, k: int = 10) -> float:
    gains_k = gains[:k]
    if gains_k.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, gains_k.size + 2, dtype=np.float64))
    return float(np.sum(gains_k / discounts))


def compute_ndcg_at_10(
    df: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "target",
    group_col: str = "search_id",
    item_col: str = "item_id",
    k: int = 10,
) -> float:

    required = {group_col, item_col, target_col, score_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют колонки: {sorted(missing)}")

    work = df[[group_col, item_col, target_col, score_col]].copy()
    work[item_col] = work[item_col].astype(str)

    active_groups = (
        work.groupby(group_col, sort=False)[target_col]
        .max()
        .loc[lambda s: s > 0]
        .index
    )
    work = work[work[group_col].isin(active_groups)]
    if work.empty:
        return 0.0

    work["_neg_score"] = -work[score_col].astype(np.float64)
    work = work.sort_values([group_col, "_neg_score", item_col], kind="mergesort")

    ndcg_values: list[float] = []
    for _, grp in work.groupby(group_col, sort=False):
        gains = grp[target_col].to_numpy(dtype=np.float64)
        ideal_gains = np.sort(gains)[::-1]
        idcg = _dcg_at_k(ideal_gains, k=k)
        if idcg <= 0.0:
            continue
        dcg = _dcg_at_k(gains, k=k)
        ndcg_values.append(dcg / idcg)

    return float(np.mean(ndcg_values)) if ndcg_values else 0.0