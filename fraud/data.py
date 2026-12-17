"""Loading the credit card fraud dataset and the shared preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"
# Same file as Kaggle "Credit Card Fraud Detection" (ULB), mirrored by TensorFlow's tutorials.
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_FEATURES + ["Amount"]


def load() -> pd.DataFrame:
    """Read the full dataset, downloading it on first use (~150 MB)."""
    if not RAW_CSV.exists():
        import urllib.request

        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, RAW_CSV)
    df = pd.read_csv(RAW_CSV)
    if len(df) != 284_807 or df[TARGET].sum() != 492:
        raise ValueError(f"Unexpected data: {len(df)} rows, {df[TARGET].sum()} frauds. Delete {RAW_CSV} and retry.")
    df[TARGET] = df[TARGET].astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Amount is heavily skewed, so log it before scaling. V1-V28 are already PCA outputs."""
    return ColumnTransformer(
        [
            ("v", StandardScaler(), PCA_FEATURES),
            ("amount", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), ["Amount"]),
        ],
        verbose_feature_names_out=False,
    )
