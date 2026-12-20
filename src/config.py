from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[1]
    raw_dir: Path = root / "data" / "raw"
    processed_dir: Path = root / "data" / "processed"
    outputs_dir: Path = root / "outputs"
    models_dir: Path = outputs_dir / "models"

    @property
    def train_path(self) -> Path:
        return self.raw_dir / "train.csv.gz"

    @property
    def test_path(self) -> Path:
        return self.raw_dir / "test.csv.gz"

    @property
    def sample_sub_path(self) -> Path:
        return self.raw_dir / "sample_submission.csv"

    @property
    def pack_script_path(self) -> Path:
        return self.raw_dir / "pack_submission.py"

    @property
    def submission_path(self) -> Path:
        return self.outputs_dir / "submission.csv"

    @property
    def packed_output_path(self) -> Path:
        return self.outputs_dir / "submission-top10.txt"

    @property
    def train_cache_path(self) -> Path:
        return self.processed_dir / "train_feat.pkl"

    @property
    def test_cache_path(self) -> Path:
        return self.processed_dir / "test_feat.pkl"


PATHS = Paths()
RANDOM_SEED = 42

GROUP_COL = "search_id"
ITEM_COL = "item_id"
TARGET_COL = "target"
TIME_COL = "day"

TEXT_COLS = ("query", "title")
CAT_COLS = ("category", "user_known", "user_history_present")