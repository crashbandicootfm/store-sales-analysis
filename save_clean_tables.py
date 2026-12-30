from pathlib import Path

import pandas as pd

CLEAN_PATH = Path(__file__).resolve().parent / "clean"


def save_clean_table(df: pd.DataFrame, name: str) -> Path:
    """Save a table to clean/<name>.csv without the index."""
    CLEAN_PATH.mkdir(exist_ok=True)

    path = CLEAN_PATH / f"{name}.csv"
    df.to_csv(path, index=False)

    print("Saved:", path)

    return path


def load_clean_table(
    name: str,
    date_columns: list[str] | None = None,
    dtypes: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load clean/<name>.csv; CSV keeps only text, so dates and nullable types are restored here."""
    return pd.read_csv(CLEAN_PATH / f"{name}.csv", parse_dates=date_columns, dtype=dtypes)


def verify_clean_table(
    original: pd.DataFrame,
    reloaded: pd.DataFrame,
    name: str,
    date_columns: list[str],
) -> None:
    """Compare a table with its reloaded copy: columns, shape, dtypes, dates and values."""
    print(f"Check {name}:")
    print("Same columns:", list(original.columns) == list(reloaded.columns))
    print("Shape:", original.shape, "->", reloaded.shape)

    changed_types = {
        column: (str(original[column].dtype), str(reloaded[column].dtype))
        for column in original.columns
        if column not in date_columns and original[column].dtype != reloaded[column].dtype
    }
    print("Changed dtypes (original -> reloaded):", changed_types or "none")

    for column in date_columns:
        is_datetime = pd.api.types.is_datetime64_any_dtype(reloaded[column])
        print(
            f"{column}: datetime = {is_datetime},",
            f"NaT {original[column].isna().sum()} -> {reloaded[column].isna().sum()},",
            f"range {reloaded[column].min()} .. {reloaded[column].max()}",
        )

    try:
        pd.testing.assert_frame_equal(original.reset_index(drop=True), reloaded, check_dtype=False)
        print("Values equal: True")
    except AssertionError as error:
        print("Values equal: False")
        print(error)


def save_and_verify_parquet(df: pd.DataFrame, name: str, csv_path: Path) -> None:
    """Save a table as Parquet, load it back and compare dtypes and file size with CSV."""
    parquet_path = CLEAN_PATH / f"{name}.parquet"

    try:
        df.to_parquet(parquet_path, index=False)
    except ImportError:
        print("Parquet skipped: install pyarrow (pip install pyarrow)")
        return

    reloaded = pd.read_parquet(parquet_path)

    print(f"Check {name} (parquet):")
    print("Dtypes identical:", bool((df.dtypes == reloaded.dtypes).all()))

    try:
        pd.testing.assert_frame_equal(df.reset_index(drop=True), reloaded)  # dtypes are checked too
        print("Values equal: True")
    except AssertionError as error:
        print("Values equal: False")
        print(error)

    csv_size = csv_path.stat().st_size / 1024
    parquet_size = parquet_path.stat().st_size / 1024
    print(f"Size: csv {csv_size:.1f} KB, parquet {parquet_size:.1f} KB, ratio {csv_size / parquet_size:.1f}x")


def save_and_verify(
    df: pd.DataFrame,
    name: str,
    date_columns: list[str] | None = None,
    dtypes: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Save a cleaned table to CSV and Parquet, load it back and check that nothing was lost."""
    csv_path = save_clean_table(df, name)

    reloaded = load_clean_table(name, date_columns, dtypes)
    verify_clean_table(df, reloaded, name, date_columns or [])

    save_and_verify_parquet(df, name, csv_path)

    return reloaded