"""
Utility helpers used across modules.
Keep these *pure* (no Streamlit calls) so they're easy to unit-test.
"""

import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import Union, Optional
from .config import (
    STANDARD_DATE_FORMAT,
    ACCEPTED_DATE_FORMATS,
    DRAW_DATE_COLUMN,
)

# ------------------------------------------------------------------ #
# Date/Time Utilities
# ------------------------------------------------------------------ #
def parse_date_flexible(date_str: str) -> Optional[datetime]:
    """
    Parse a date string using multiple format attempts.
    Returns datetime object or None if parsing fails.

    Args:
        date_str: String representation of a date

    Returns:
        datetime object or None
    """
    if pd.isna(date_str) or date_str == "":
        return None

    # Try each accepted format
    for fmt in ACCEPTED_DATE_FORMATS:
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except (ValueError, TypeError):
            continue

    # If all formats fail, try pandas to_datetime as last resort
    try:
        return pd.to_datetime(date_str, errors='raise')
    except:
        return None


def format_date_standard(dt: Union[datetime, date, pd.Timestamp, str]) -> str:
    """
    Convert any date representation to standard YYYY-MM-DD format.

    Args:
        dt: Date in various formats (datetime, date, Timestamp, or string)

    Returns:
        Date string in YYYY-MM-DD format
    """
    if pd.isna(dt):
        return ""

    # Handle string input
    if isinstance(dt, str):
        parsed = parse_date_flexible(dt)
        if parsed is None:
            return ""
        dt = parsed

    # Handle pandas Timestamp
    if isinstance(dt, pd.Timestamp):
        return dt.strftime(STANDARD_DATE_FORMAT)

    # Handle datetime/date objects
    if isinstance(dt, (datetime, date)):
        return dt.strftime(STANDARD_DATE_FORMAT)

    return ""


def standardize_date_column(df: pd.DataFrame, col: str = DRAW_DATE_COLUMN) -> pd.DataFrame:
    """
    Standardize a date column to YYYY-MM-DD format.

    Args:
        df: DataFrame containing the date column
        col: Name of the date column to standardize

    Returns:
        DataFrame with standardized date column
    """
    if col not in df.columns:
        return df

    # Convert to datetime first
    df[col] = pd.to_datetime(df[col], errors='coerce')

    # Format to standard string format
    df[col] = df[col].dt.strftime(STANDARD_DATE_FORMAT)

    # Remove any rows with invalid dates (NaT converted to 'NaT' string)
    df = df[df[col] != 'NaT'].copy()

    return df


def validate_date_format(date_str: str) -> bool:
    """
    Check if a date string is in the standard YYYY-MM-DD format.

    Args:
        date_str: Date string to validate

    Returns:
        True if format is correct, False otherwise
    """
    try:
        datetime.strptime(date_str, STANDARD_DATE_FORMAT)
        return True
    except (ValueError, TypeError):
        return False


# ------------------------------------------------------------------ #
# General-purpose helpers
# ------------------------------------------------------------------ #
def to_datetime(df: pd.DataFrame, col: str = "draw_date") -> pd.Series:
    """Ensures a column is pandas datetime, returns the converted Series."""
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df[col]


def percentile_of_series(series: pd.Series, value: float) -> float:
    """
    Manual percentile without scipy; returns a 0-100 float.
    """
    return 100.0 * (series < value).mean()


def rolling_delta(series: pd.Series, window: int) -> float:
    """
    Difference between the sum of the last *window* observations
    and the preceding *window*.
    """
    if len(series) < 2 * window:
        return np.nan
    recent = series[-window:].sum()
    prev = series[-2*window:-window].sum()
    return recent - prev


# ------------------------------------------------------------------ #
# Colour scales (centralised so charts stay consistent)
# ------------------------------------------------------------------ #
COLOR_HOT = "#d62728"   # red
COLOR_COLD = "#1f77b4"  # blue
COLOR_NEUTRAL = "#2ca02c"  # green
