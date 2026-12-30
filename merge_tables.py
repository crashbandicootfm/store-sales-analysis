"""Merge the cleaned order_items, orders, products and customers tables into one DataFrame."""

import pandas as pd

from save_clean_tables import load_clean_table


def merge_many_to_one(
    left: pd.DataFrame,
    right: pd.DataFrame,
    key: str,
    suffix: str,
    table_name: str,
) -> pd.DataFrame:
    """Left-join a lookup table on key; validate raises an error if the key is not unique in right."""
    merged = left.merge(
        right,
        on=key,
        how="left",  # keep every row of left even if the key is not found in right
        validate="many_to_one",
        suffixes=("", suffix),  # suffix is added only to columns with clashing names from right
        indicator=True,
    )

    unmatched_count = int((merged["_merge"] == "left_only").sum())
    print(f"{table_name}: rows {len(left)} -> {len(merged)}, keys not found: {unmatched_count}")

    return merged.drop(columns="_merge")


def check_row_count(merged: pd.DataFrame, order_items: pd.DataFrame) -> None:
    """Make sure the merges did not multiply or lose rows of order_items."""
    if len(merged) != len(order_items):
        raise ValueError(f"Row count changed: {len(order_items)} -> {len(merged)}")

    print("Row count OK:", len(merged))


def build_master_table() -> pd.DataFrame:
    """Load the cleaned tables and merge them into one table with a row per order item."""
    order_items = load_clean_table("order_items")
    orders = load_clean_table("orders", date_columns=["order_date"])
    products = load_clean_table("products")
    customers = load_clean_table(
        "customers",
        date_columns=["signup_date"],
        dtypes={"birth_year_clean": "Int64"},
    )

    merged = merge_many_to_one(order_items, orders, "order_id", "_order", "orders")
    merged = merge_many_to_one(merged, products, "product_id", "_product", "products")
    merged = merge_many_to_one(merged, customers, "customer_id", "_customer", "customers")

    check_row_count(merged, order_items)

    return merged


def main() -> None:
    """Build the single table and print a short overview."""
    merged = build_master_table()

    print("Shape:", merged.shape)
    print(merged.head())
    print(merged.dtypes)


if __name__ == "__main__":
    main()