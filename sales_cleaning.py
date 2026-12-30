from pathlib import Path

import pandas as pd

from save_clean_tables import save_and_verify

DATA_PATH = Path(__file__).resolve().parent / "data"


def load_dataframe(path: Path) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def normalize_order_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse order_date from ISO (YYYY-MM-DD) or dotted (DD.MM.YYYY) format."""
    result = df.copy()
    raw_dates = df["order_date"]

    iso_dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    dot_dates = pd.to_datetime(raw_dates, format="%d.%m.%Y", errors="coerce")
    result["order_date"] = iso_dates.fillna(dot_dates)

    unparsed_mask = result["order_date"].isna() & raw_dates.notna()
    unparsed_count = int(unparsed_mask.sum())
    if unparsed_count:
        print(f"Unparsed dates ({unparsed_count}):", raw_dates[unparsed_mask].head(10).tolist())
    else:
        print("All non-null order_date values parsed successfully")

    return result


def normalize_status(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace and lowercase the status column."""
    result = df.copy()
    result["status"] = result["status"].str.strip().str.lower()

    print("Status distribution:")
    print(result["status"].value_counts(dropna=False))

    return result


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and print duplicate/uniqueness stats."""
    duplicates_before = int(df.duplicated().sum())
    result = df.drop_duplicates()

    print("Duplicates removed:", duplicates_before)
    print("order_id unique:", df["order_id"].is_unique, "->", result["order_id"].is_unique)

    return result


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline on the orders DataFrame."""
    return (
        df.pipe(normalize_order_date)
        .pipe(normalize_status)
        .pipe(remove_duplicates)
    )


def main() -> None:
    """Clean the orders table and save the cleaned orders tables."""
    orders = load_dataframe(DATA_PATH / "orders.csv")
    order_items = load_dataframe(DATA_PATH / "order_items.csv")

    cleaned_orders = clean_orders(orders)
    print("Orders shape:", orders.shape, "->", cleaned_orders.shape)

    save_and_verify(cleaned_orders, "orders", date_columns=["order_date"])
    save_and_verify(order_items, "order_items")


if __name__ == "__main__":
    main()