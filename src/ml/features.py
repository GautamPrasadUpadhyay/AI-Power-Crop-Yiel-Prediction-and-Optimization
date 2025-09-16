"""
Feature engineering utilities for crop yield modeling.

This module provides helpers used during training and by tests:
- normalize_per_ha: derive per-hectare features
- create_features: assemble feature matrix and target
- fill_missing_values: basic imputation for numeric and categorical
- validate_input_data: lightweight validation and warnings
- get_feature_summary: quick EDA-style summary
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


REQUIRED_MODEL_COLUMNS: List[str] = [
    "area",
    "rainfall",
    "temperature",
    "fertilizer",
    "pesticide",
    "yield",
]


def normalize_per_ha(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-hectare features for fertilizer and pesticide.

    Required columns: "fertilizer", "pesticide", "area".
    Division by zero will yield inf/NaN which the caller/tests handle.
    """
    # Will raise KeyError if any column missing (expected by tests)
    fertilizer = df["fertilizer"]
    pesticide = df["pesticide"]
    area = df["area"]

    # Perform element-wise division; let pandas handle zero/NaN semantics
    df = df.copy()
    df["fertilizer_per_ha"] = fertilizer / area
    df["pesticide_per_ha"] = pesticide / area
    return df


def create_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Create feature matrix X and target y with expected columns.

    Returns (X, y, numeric_features, categorical_features)
    """
    if "yield" not in df.columns:
        # Expected by tests to raise KeyError when target missing
        raise KeyError("Missing required target column 'yield'")

    # Ensure per-hectare features exist
    df_norm = normalize_per_ha(df)

    numeric_features: List[str] = [
        "area",
        "rainfall",
        "temperature",
        "fertilizer_per_ha",
        "pesticide_per_ha",
    ]
    categorical_features: List[str] = [
        "state",
        "district",
        "crop",
        "season",
        "soil_type",
        "irrigation",
        "seed_variety",
    ]

    # Select existing columns; missing categorical will naturally KeyError in tests that expect specific data
    X = df_norm[numeric_features + categorical_features].copy()
    y = df_norm["yield"].copy()
    return X, y, numeric_features, categorical_features


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN for numeric with median, categorical with mode.

    Returns a new DataFrame.
    """
    result = df.copy()

    # Numeric columns
    numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        median_value = result[col].median()
        result[col] = result[col].fillna(median_value)

    # Categorical/object columns
    categorical_cols = result.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in categorical_cols:
        if result[col].isnull().any():
            # mode() returns Series; pick first mode if available
            modes = result[col].mode(dropna=True)
            if len(modes) > 0:
                mode_value = modes.iloc[0]
                result[col] = result[col].fillna(mode_value)

    return result


def validate_input_data(df: pd.DataFrame) -> Dict[str, object]:
    """Validate presence of required columns and flag suspicious values.

    Returns dict with keys: is_valid (bool), errors (list), warnings (list)
    """
    errors: List[str] = []
    warnings: List[str] = []

    missing = [c for c in REQUIRED_MODEL_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")

    # Warn (but do not fail) on negative numeric values
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        has_negative = (df[numeric_cols] < 0).any().any()
        if has_negative:
            warnings.append("Data contains negative values in numeric columns; please review.")

    is_valid = len(errors) == 0
    return {"is_valid": is_valid, "errors": errors, "warnings": warnings}


def get_feature_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Produce a light-weight summary for numeric and categorical features."""
    summary: Dict[str, object] = {}
    summary["shape"] = tuple(df.shape)

    # Missing values per column
    summary["missing_values"] = df.isnull().sum().to_dict()

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_summary: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        s = df[col]
        numeric_summary[col] = {
            "count": float(s.count()),
            "mean": float(s.mean()) if s.count() else np.nan,
            "std": float(s.std()) if s.count() > 1 else np.nan,
            "min": float(s.min()) if s.count() else np.nan,
            "max": float(s.max()) if s.count() else np.nan,
        }
    summary["numeric_summary"] = numeric_summary

    # Categorical summary
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    categorical_summary: Dict[str, Dict[str, object]] = {}
    for col in categorical_cols:
        s = df[col]
        mode_series = s.mode(dropna=True)
        most_common = mode_series.iloc[0] if len(mode_series) > 0 else None
        categorical_summary[col] = {
            "unique": int(s.nunique(dropna=True)),
            "most_common": most_common,
        }
    summary["categorical_summary"] = categorical_summary

    return summary

