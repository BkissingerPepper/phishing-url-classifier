"""Load the PhiUSIIL Phishing URL Dataset (UCI id=967).

The dataset is CC BY 4.0 and ships ~235k labelled URLs with pre-extracted
features plus a raw-URL column. We pull it via the `ucimlrepo` package so a
fresh clone needs no manual download.

LABEL POLARITY: do not assume which integer means "phishing". This loader
returns labels as-is and `summarize()` prints the distribution so you can
confirm against the UCI dataset page before trusting any metric.
"""

from __future__ import annotations

import pandas as pd

UCI_DATASET_ID = 967
URL_COLUMN_CANDIDATES = ("URL", "url", "Url")


def load_raw() -> tuple[pd.DataFrame, pd.Series]:
    """Return (features_df, labels_series). Requires `ucimlrepo` + network."""
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=UCI_DATASET_ID)
    X = ds.data.features
    y = ds.data.targets
    if isinstance(y, pd.DataFrame):  # targets ships as single-column frame
        y = y.iloc[:, 0]
    return X, y


def find_url_column(df: pd.DataFrame) -> str | None:
    """Locate the raw-URL column so we can recompute our own lexical features."""
    for name in URL_COLUMN_CANDIDATES:
        if name in df.columns:
            return name
    for col in df.columns:
        if "url" in col.lower():
            return col
    return None


def summarize(X: pd.DataFrame, y: pd.Series) -> None:
    print(f"Rows: {len(X):,}  |  Feature columns: {X.shape[1]}")
    print("\nClass distribution (confirm which label is phishing on the UCI page):")
    print(y.value_counts())
    print(f"\nDetected raw-URL column: {find_url_column(X)!r}")


if __name__ == "__main__":
    X, y = load_raw()
    summarize(X, y)
