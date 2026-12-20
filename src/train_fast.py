import argparse
import pickle
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold

from src.config import GROUP_COL, ITEM_COL, PATHS, RANDOM_SEED, TARGET_COL
from src.features import build_features, get_categorical_cols
from src.metrics import compute_ndcg_at_10


def _load_or_build_train(rebuild_cache: bool = False) -> tuple[pd.DataFrame, list[str]]:
    PATHS.processed_dir.mkdir(parents=True, exist_ok=True)
    if PATHS.train_cache_path.exists() and not rebuild_cache:
        with PATHS.train_cache_path.open("rb") as f:
            return pickle.load(f)

    train_df = pd.read_csv(PATHS.train_path, compression="gzip", dtype={ITEM_COL: str})
    train_feat, feature_cols = build_features(train_df)
    train_feat = train_feat.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)

    with PATHS.train_cache_path.open("wb") as f:
        pickle.dump((train_feat, feature_cols), f, protocol=pickle.HIGHEST_PROTOCOL)
    return train_feat, feature_cols


def _prepare_lgb_frame(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    x = df[feature_cols].copy()
    for col in cat_cols:
        x[col] = x[col].astype("category")
    # Если location_id остался в числовом виде — приводим к float32/int32
    if "location_id" in x.columns and x["location_id"].dtype == object:
        x["location_id"] = pd.to_numeric(x["location_id"], errors="coerce").fillna(-1).astype(np.int32)
    return x


def train_fast(
    model_name: str = "lgb",
    n_splits: int = 3,
    max_groups: int | None = None,
    iterations: int = 600,
    rebuild_cache: bool = False,
) -> float:
    train_feat, feature_cols = _load_or_build_train(rebuild_cache=rebuild_cache)

    if max_groups is not None:
        keep_groups = train_feat[GROUP_COL].drop_duplicates().iloc[:max_groups]
        train_feat = train_feat[train_feat[GROUP_COL].isin(set(keep_groups))].reset_index(drop=True)

    cat_cols = get_categorical_cols(train_feat)
    groups = train_feat[GROUP_COL].to_numpy()
    y = train_feat[TARGET_COL].to_numpy(dtype=np.float32)
    oof = np.zeros(len(train_feat), dtype=np.float64)

    gkf = GroupKFold(n_splits=n_splits)
    PATHS.models_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_feat, y, groups=groups)):
        tr_df = train_feat.iloc[tr_idx]
        va_df = train_feat.iloc[va_idx]

        if model_name == "lgb":
            x_tr = _prepare_lgb_frame(tr_df, feature_cols, cat_cols)
            x_va = _prepare_lgb_frame(va_df, feature_cols, cat_cols)
            tr_groups = tr_df.groupby(GROUP_COL, sort=False).size().to_numpy()
            va_groups = va_df.groupby(GROUP_COL, sort=False).size().to_numpy()

            model = LGBMRanker(
                objective="lambdarank",
                ndcg_eval_at=[10],
                n_estimators=iterations,
                learning_rate=0.06,
                num_leaves=63,
                subsample_for_bin=200_000,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                n_jobs=-1,
                random_state=RANDOM_SEED + fold,
            )
            model.fit(
                x_tr,
                tr_df[TARGET_COL].to_numpy(dtype=np.int32),
                group=tr_groups,
                eval_set=[(x_va, va_df[TARGET_COL].to_numpy(dtype=np.int32))],
                eval_group=[va_groups],
            )
            preds = model.predict(x_va)
            with (PATHS.models_dir / f"lgb_fold_{fold}.pkl").open("wb") as f:
                pickle.dump(model, f)
        else:
            tr_pool = Pool(tr_df[feature_cols], label=tr_df[TARGET_COL].to_numpy(dtype=np.float32), group_id=tr_df[GROUP_COL].to_numpy(), cat_features=cat_cols)
            va_pool = Pool(va_df[feature_cols], label=va_df[TARGET_COL].to_numpy(dtype=np.float32), group_id=va_df[GROUP_COL].to_numpy(), cat_features=cat_cols)

            model = CatBoostRanker(
                loss_function="YetiRank",
                eval_metric="NDCG:top=10",
                iterations=iterations,
                learning_rate=0.08,
                depth=6,
                rsm=0.8,
                random_seed=RANDOM_SEED + fold,
                task_type="CPU",
                thread_count=-1,
                verbose=150,
            )
            model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=80, use_best_model=True)
            preds = model.predict(va_pool)
            model.save_model(str(PATHS.models_dir / f"catboost_fast_fold_{fold}.cbm"))

        oof[va_idx] = preds
        fold_eval = pd.DataFrame({
            GROUP_COL: va_df[GROUP_COL].to_numpy(),
            ITEM_COL: va_df[ITEM_COL].to_numpy(),
            TARGET_COL: va_df[TARGET_COL].to_numpy(),
            "score": preds,
        })
        print(f"[{model_name} | Fold {fold}] NDCG@10 = {compute_ndcg_at_10(fold_eval):.6f}")

    oof_eval = pd.DataFrame({
        GROUP_COL: train_feat[GROUP_COL].to_numpy(),
        ITEM_COL: train_feat[ITEM_COL].to_numpy(),
        TARGET_COL: train_feat[TARGET_COL].to_numpy(),
        "score": oof,
    })
    cv_ndcg = compute_ndcg_at_10(oof_eval)
    print(f"=== {model_name.upper()} OOF NDCG@10: {cv_ndcg:.6f} ===")
    return cv_ndcg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgb", "cb"], default="lgb")
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    train_fast(
        model_name=args.model,
        n_splits=args.splits,
        max_groups=args.max_groups,
        iterations=args.iterations,
        rebuild_cache=args.rebuild_cache,
    )


if __name__ == "__main__":
    main()