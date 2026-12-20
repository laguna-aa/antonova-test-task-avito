import re
import numpy as np
import pandas as pd

from src.config import CAT_COLS, GROUP_COL, ITEM_COL, TARGET_COL, TEXT_COLS

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def get_categorical_cols(df: pd.DataFrame) -> list[str]:
    return [col for col in CAT_COLS if col in df.columns]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out[ITEM_COL] = out[ITEM_COL].astype(str)

    query_series = out["query"].fillna("").astype(str) if "query" in out.columns else pd.Series("", index=out.index)
    title_series = out["title"].fillna("").astype(str) if "title" in out.columns else pd.Series("", index=out.index)

    out["query_len"] = query_series.str.len().astype(np.int32)
    out["title_len"] = title_series.str.len().astype(np.int32)
    out["query_is_missing"] = (query_series.str.strip() == "").astype(np.int8)
    out["title_is_missing"] = (title_series.str.strip() == "").astype(np.int8)
    out["title_has_hidden_marker"] = title_series.str.contains(
        r"\[скрыто\]", regex=True, case=False
    ).astype(np.int8)

    overlap_ratio = np.zeros(len(out), dtype=np.float32)
    overlap_count = np.zeros(len(out), dtype=np.int16)
    for idx, (q, t) in enumerate(zip(query_series, title_series)):
        q_tokens = _tokenize(q)
        if not q_tokens:
            continue
        inter = len(q_tokens & _tokenize(t))
        overlap_count[idx] = inter
        overlap_ratio[idx] = inter / len(q_tokens)

    out["query_title_token_overlap"] = overlap_count
    out["query_title_coverage"] = overlap_ratio
    out["query_docs_count"] = out.groupby(GROUP_COL)[ITEM_COL].transform("count").astype(np.int32)

    if "location_id" in out.columns:
        loc_counts = out["location_id"].value_counts()
        out["location_freq"] = out["location_id"].map(loc_counts).fillna(0).astype(np.int32)

    if "pctr" in out.columns:
        pctr = pd.to_numeric(out["pctr"], errors="coerce").fillna(0.0).astype(np.float64)
        grp_pctr_max = pctr.groupby(out[GROUP_COL]).transform("max")
        grp_pctr_mean = pctr.groupby(out[GROUP_COL]).transform("mean")
        out["pctr_clean"] = pctr.astype(np.float32)
        out["pctr_rank_in_query"] = pctr.groupby(out[GROUP_COL]).rank(ascending=False, method="min").astype(np.float32)
        out["pctr_diff_max"] = (pctr - grp_pctr_max).astype(np.float32)
        out["pctr_ratio_mean"] = (pctr / (grp_pctr_mean + 1e-9)).astype(np.float32)

    if "price" in out.columns:
        price = pd.to_numeric(out["price"], errors="coerce").astype(np.float64)
        grp_price_med = price.groupby(out[GROUP_COL]).transform("median")
        out["price_log1p"] = np.log1p(price.clip(lower=0.0)).astype(np.float32)
        out["price_rel_query_median"] = (price / (grp_price_med + 1.0)).astype(np.float32)

    if "item_age_days" in out.columns:
        age = pd.to_numeric(out["item_age_days"], errors="coerce").astype(np.float64)
        out["age_log1p"] = np.log1p(age.clip(lower=0.0)).astype(np.float32)
        out["age_diff_query_mean"] = (age - age.groupby(out[GROUP_COL]).transform("mean")).astype(np.float32)

    if {"user_views_7d", "user_item_views_7d"}.issubset(out.columns):
        u_views = pd.to_numeric(out["user_views_7d"], errors="coerce").fillna(0.0)
        ui_views = pd.to_numeric(out["user_item_views_7d"], errors="coerce").fillna(0.0)
        out["user_item_view_share"] = (ui_views / (u_views + 1.0)).astype(np.float32)

    if {"price", "user_logcat_median_view_price_7d"}.issubset(out.columns):
        price = pd.to_numeric(out["price"], errors="coerce")
        med_price = pd.to_numeric(out["user_logcat_median_view_price_7d"], errors="coerce")
        out["price_diff_user_logcat_med"] = (price - med_price).astype(np.float32)

    for col in get_categorical_cols(out):
        out[col] = out[col].fillna("MISSING").astype(str)

    drop_cols = {TARGET_COL, GROUP_COL, ITEM_COL, *TEXT_COLS}
    feature_cols = [col for col in out.columns if col not in drop_cols]
    return out, feature_cols