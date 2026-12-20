import argparse
import pickle
import subprocess
import sys
import numpy as np
import pandas as pd

from src.config import GROUP_COL, ITEM_COL, PATHS
from src.features import build_features, get_categorical_cols


def _prepare_lgb_frame(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    x = df[feature_cols].copy()
    for col in cat_cols:
        x[col] = x[col].astype("category")
    if "location_id" in x.columns and x["location_id"].dtype == object:
        x["location_id"] = pd.to_numeric(x["location_id"], errors="coerce").fillna(-1).astype(np.int32)
    return x


def generate_submission(n_folds: int = 3, rebuild_cache: bool = False) -> None:
    PATHS.processed_dir.mkdir(parents=True, exist_ok=True)
    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)

    if PATHS.test_cache_path.exists() and not rebuild_cache:
        with PATHS.test_cache_path.open("rb") as f:
            test_feat, feature_cols = pickle.load(f)
    else:
        test_df = pd.read_csv(PATHS.test_path, compression="gzip", dtype={ITEM_COL: str})
        test_feat, feature_cols = build_features(test_df)
        with PATHS.test_cache_path.open("wb") as f:
            pickle.dump((test_feat, feature_cols), f, protocol=pickle.HIGHEST_PROTOCOL)

    cat_cols = get_categorical_cols(test_feat)
    x_test = _prepare_lgb_frame(test_feat, feature_cols, cat_cols)

    preds = np.zeros(len(test_feat), dtype=np.float64)
    for fold in range(n_folds):
        model_path = PATHS.models_dir / f"lgb_fold_{fold}.pkl"
        with model_path.open("rb") as f:
            model = pickle.load(f)
        preds += model.predict(x_test) / n_folds

    pred_map = pd.DataFrame({
        GROUP_COL: test_feat[GROUP_COL],
        ITEM_COL: test_feat[ITEM_COL].astype(str),
        "score": preds,
    })

    sample_sub = pd.read_csv(PATHS.sample_sub_path, dtype={ITEM_COL: str})
    sub = sample_sub.drop(columns=["score"], errors="ignore").merge(
        pred_map, on=[GROUP_COL, ITEM_COL], how="left"
    )

    if len(sub) != len(sample_sub):
        raise ValueError(f"Несовпадение числа строк: {len(sub)} vs {len(sample_sub)}")
    if sub["score"].isna().any():
        raise ValueError("Есть пропуски в score после merge с sample_submission.csv")
    if not np.isfinite(sub["score"]).all():
        raise ValueError("В score есть NaN или inf")

    sub.to_csv(PATHS.submission_path, index=False)
    print(f"Сохранён {PATHS.submission_path} (строк: {len(sub)})")

    cmd = [
        sys.executable,
        str(PATHS.pack_script_path),
        str(PATHS.submission_path),
        "--candidates",
        str(PATHS.test_path),
        "--output",
        str(PATHS.packed_output_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"Упакован файл: {PATHS.packed_output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    generate_submission(n_folds=args.splits, rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    main()