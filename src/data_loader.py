"""
Data loader module for EvalAI (ASAG2024 Dataset)
"""
import os
from pathlib import Path
import pandas as pd

HF_BASE_URL = "hf://datasets/Meyerger/ASAG2024/"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def get_dataset_path(split: str = "train", processed: bool = False) -> Path:
    """Get the local path for a dataset split."""
    folder = "processed" if processed else "raw"
    filename = f"{split}_clean.parquet" if processed else f"{split}.parquet"
    return PROJECT_ROOT / "dataset" / folder / filename

def load_split(split: str = "train", processed: bool = False) -> pd.DataFrame:
    """
    Load a single split (train, validation, test).
    Checks local disk first; if not found, falls back to Hugging Face.
    """
    local_path = get_dataset_path(split, processed)
    if local_path.exists():
        return pd.read_parquet(local_path)
    
    # Fallback to Hugging Face
    url = f"{HF_BASE_URL}{split}.parquet"
    print(f"Loading {split} split from Hugging Face: {url} ...")
    df = pd.read_parquet(url)
    
    # Save to local raw directory for caching
    local_raw_path = get_dataset_path(split, processed=False)
    local_raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(local_raw_path, index=False)
    
    if processed:
        return clean_data(df)
    return df

def load_all_splits(processed: bool = False):
    """Load train, validation, and test dataframes."""
    train_df = load_split("train", processed=processed)
    val_df = load_split("validation", processed=processed)
    test_df = load_split("test", processed=processed)
    return train_df, val_df, test_df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans text columns by stripping whitespace and converting empty strings to NA.
    Preserves numerical target variables and weights.
    """
    df_clean = df.copy()
    text_cols = df_clean.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df_clean[col] = (
            df_clean[col]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )
    return df_clean

if __name__ == "__main__":
    train, val, test = load_all_splits(processed=True)
    print("Train shape:", train.shape)
    print("Validation shape:", val.shape)
    print("Test shape:", test.shape)
    print("Columns:", train.columns.tolist())
