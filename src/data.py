"""Loading and light cleaning. Imputation/encoding happen later, inside the pipeline."""
from pathlib import Path

import pandas as pd

from .config import CATEGORY_FIXES, DEFAULT_DATA_FILES, ID_COL, TARGET


def find_data_file(path=None) -> Path:
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {p}")
        return p
    for p in DEFAULT_DATA_FILES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Dataset not found. Place 'E Commerce Dataset.xlsx' in the data/ folder "
        "or run: python -m src.train --data <path>"
    )


def load_data(path=None) -> pd.DataFrame:
    p = find_data_file(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    try:
        return pd.read_excel(p, sheet_name="E Comm")  # sheet name in the Kaggle file
    except ValueError:
        return pd.read_excel(p)


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate labels (CC/Credit Card, COD/Cash on Delivery, Phone/Mobile Phone)."""
    df = df.copy()
    for col, mapping in CATEGORY_FIXES.items():
        if col in df.columns:
            df[col] = df[col].replace(mapping)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_categories(df)
    if ID_COL in df.columns:
        df = df.drop(columns=ID_COL)
    # Rows are NOT dropped for missing values; the pipeline imputes them instead.
    df = df.dropna(subset=[TARGET])
    return df.reset_index(drop=True)
