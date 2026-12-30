from pathlib import Path

import pandas as pd

from save_clean_tables import save_and_verify

DATA_PATH = Path("data")

EXPENSIVE_PRICE = 200
MIN_CUSTOMER_AGE = 14
MAX_CUSTOMER_AGE = 100


def load_dataframe(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame."""
    return pd.read_csv(path)


def inspect_dataframe(table: pd.DataFrame, table_name: str) -> None:
    """Print the basic overview of a table."""
    print("Table:", table_name)

    print("Shape:", table.shape)

    print("First 5 rows:")
    print(table.head())

    print("Data types:")
    print(table.dtypes)

    print("Info:")
    table.info()

    print("Descriptive statistics:")
    print(table.describe(include="all"))  # include="all" - numeric and text columns

    print("Missing values by column:")
    print(table.isna().sum())

    print("Duplicated rows:", table.duplicated().sum())


def filtering_products_dataframe(df: pd.DataFrame) -> None:
    """Show column selection, row slicing and filtering of products."""
    name_and_price = df[["product_name", "price"]]
    print(name_and_price)

    rows_by_position = df.iloc[10:21]  # iloc: the end is NOT included
    print("Rows 10-20 by position:")
    print(rows_by_position)

    rows_by_label = df.loc[10:20, ["product_name", "price"]]  # loc: the end IS included
    print("Rows 10-20 by label:")
    print(rows_by_label)

    expensive_electronics = df[(df["category"] == "Electronics") & (df["price"] > EXPENSIVE_PRICE)]
    print(f"Electronics > {EXPENSIVE_PRICE}:", len(expensive_electronics))
    print(df["category"].value_counts(dropna=False))

    electronics_query = df.query("category == 'Electronics' and price > @EXPENSIVE_PRICE")
    print("Query result:", len(electronics_query))


def create_margin_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add absolute margin and margin in percent."""
    result = df.copy()
    result["margin"] = result["price"] - result["cost"]
    result["margin_pct"] = result["margin"] / result["price"] * 100

    print("Margin column:")
    print(result[["product_name", "price", "cost", "margin", "margin_pct"]].head(10))

    return result


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Strip spaces and lowercase the category names."""
    result = df.copy()
    result["category"] = result["category"].str.strip().str.lower()

    print("Sorted categories:")
    print(result["category"].value_counts())

    return result


def count_empty_brand(df: pd.DataFrame) -> None:
    """Print the number of products without a brand."""
    missing_count = df["brand"].isna().sum()

    print("Missing count:", missing_count)


def normalize_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, normalize city names and report missing values."""
    print("Duplicated rows before:", df.duplicated().sum())

    result = df.drop_duplicates().copy()

    print("Duplicated rows after:", result.duplicated().sum())

    result["city"] = result["city"].str.strip().str.title()

    print("Sorted cities:")
    print(result["city"].head(10))

    print("Email missing count:", result["email"].isna().sum())
    print("Birth year missing count:", result["birth_year"].isna().sum())

    return result


def unknown_customers_emails(df: pd.DataFrame) -> pd.DataFrame:
    """Replace missing emails with 'Unknown'."""
    result = df.copy()
    result["email"] = result["email"].fillna("Unknown")

    return result


def clean_birth_year(df: pd.DataFrame) -> pd.DataFrame:
    """Add birth_year_clean: valid whole years only, everything else is missing."""
    result = df.copy()

    current_year = pd.Timestamp.today().year
    print("Today:", current_year)

    min_valid_year = current_year - MAX_CUSTOMER_AGE
    max_valid_year = current_year - MIN_CUSTOMER_AGE

    is_valid_year = (
        (result["birth_year"] >= min_valid_year)
        & (result["birth_year"] <= max_valid_year)
        & (result["birth_year"] % 1 == 0)
    )

    bad_years = result[result["birth_year"].notna() & ~is_valid_year]
    print(f"Invalid birth years: {len(bad_years)}")
    print(bad_years["birth_year"].value_counts().head(10))

    result["birth_year_clean"] = result["birth_year"].where(is_valid_year, pd.NA).astype("Int64")

    return result


def signup_date_to_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Convert signup_date to datetime."""
    result = df.copy()
    result["signup_date"] = pd.to_datetime(result["signup_date"])

    print("Signup date:", result["signup_date"].head(10))

    return result


def summarize_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate products by category in a single groupby call."""
    summary = (
        df.groupby("category")
        .agg(
            products_count=("product_name", "size"),
            avg_price=("price", "mean"),
            avg_margin_pct=("margin_pct", "mean"),
            max_price=("price", "max"),
        )
        .sort_values("products_count", ascending=False)
    )

    print("Summary by category:")
    print(summary)

    return summary


def main() -> None:
    """Run the whole inspection and cleaning pipeline."""
    products = load_dataframe(DATA_PATH / "products.csv")
    customers = load_dataframe(DATA_PATH / "customers.csv")

    inspect_dataframe(products, "products")
    inspect_dataframe(customers, "customers")

    filtering_products_dataframe(products)

    products = create_margin_column(products)
    products = normalize_categories(products)
    count_empty_brand(products)

    customers = normalize_customers(customers)
    customers = unknown_customers_emails(customers)
    customers = clean_birth_year(customers)
    customers = signup_date_to_datetime(customers)

    summarize_by_category(products)

    save_and_verify(products, "products")
    save_and_verify(
        customers,
        "customers",
        date_columns=["signup_date"],
        dtypes={"birth_year_clean": "Int64"},
    )


if __name__ == "__main__":
    main()