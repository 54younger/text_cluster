from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def load_input_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    return pd.read_csv(csv_path)


def prepare_text_dataframe(df: pd.DataFrame, text_column: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' was not found in the CSV. Available columns: {list(df.columns)}")

    working_df = df.copy()
    working_df["__row_index__"] = np.arange(len(working_df))
    text_series = working_df[text_column].astype("string")
    valid_mask = text_series.notna() & text_series.str.strip().ne("")
    invalid_count = int((~valid_mask).sum())

    if invalid_count > 0:
        warnings.warn(
            f"Dropped {invalid_count} rows with missing or blank values in '{text_column}' from encoding/clustering.",
            UserWarning,
        )

    valid_df = working_df.loc[valid_mask].copy().reset_index(drop=True)
    valid_df["__text_clean__"] = valid_df[text_column].astype(str)
    texts = valid_df["__text_clean__"].tolist()

    if len(texts) == 0:
        raise ValueError("No valid text rows remain after removing missing or blank values.")

    return working_df, valid_df, texts


def export_labeled_csv(original_df: pd.DataFrame, valid_df: pd.DataFrame, output_csv_path: Path) -> Path:
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_df = original_df.copy()
    output_df["cluster_label"] = pd.Series([pd.NA] * len(output_df), dtype="Int64")
    output_df.loc[valid_df["__row_index__"].to_numpy(), "cluster_label"] = valid_df["cluster_label"].to_numpy()
    output_df.to_csv(output_csv_path, index=False)
    return output_csv_path
