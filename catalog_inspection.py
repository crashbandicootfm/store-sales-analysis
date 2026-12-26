import pandas as pd
from pathlib import Path

DATA_PATH = Path('data')

def load_dataframe(path):

    return pd.read_csv(path)


def inspect_dataframe(table, table_name):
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

def filtering_products_dataframe(df):
    name_and_price = ["product_name", "price"]
    sub = df[name_and_price]
    print(sub)

    rows_by_position = df.iloc[10:21]
    print("Rows from 10 to 20")
    print(rows_by_position)

    rows_by_label = df.loc[df.index[10:21], ["product_name", "price"]]
    print("Filtered")
    print(rows_by_label)

    expensive_electronics = df[(df["category"] == "Electronics") & (df["price"] > 200)]
    print("Electronics > 200:", len(expensive_electronics))
    print(df["category"].value_counts(dropna=False))

    electronics_query = df.query("category == 'Electronics' and price > 200")
    print("Query result:", len(electronics_query))

def create_margin_column(df):

    result = df.copy()
    result["margin"] = result["price"] - result["cost"]
    result["margin_pct"] = result["margin"] / result["price"] * 100

    print("Margin column:")
    print(result[["product_name", "price", "cost", "margin", "margin_pct"]].head(10))

    return result

def normalize_categories(df):
    result = df.copy()

    result["category"] = (
        result["category"]
        .str.strip()
        .str.lower()
    )

    # unique_categories = {}
    #
    # for category in df["category"]:
    #     if category in unique_categories:
    #         unique_categories[category] += 1
    #     else:
    #         unique_categories[category] = 1
    #
    # print("Unique categories:")
    # print(unique_categories)
    #
    # sorted_categories = sorted(unique_categories.items(), key=lambda x: x[1])
    #
    # for category, count in sorted_categories:
    #     print(category, count)

    print("Sorted categories:")
    print(result["category"].value_counts())

    return result

def count_empty_brand(df):
    missing_count = df["brand"].isna().sum()

    print("Missing count:", missing_count)

def normalize_customers(df):
    df_copy = df.copy()

    removed_duplicates = df_copy.drop_duplicates()

    duplicates_count = df_copy.duplicated().sum()
    print("Duplicated count:", duplicates_count)

    duplicates_count_after_removing = removed_duplicates.duplicated().sum()
    print("Duplicated count:", duplicates_count_after_removing)

    df_copy["city"] = (
        df_copy["city"]
        .str.strip()
        .str.title()
    )

    print("Sorted cities:")
    print(df_copy["city"].head(10))

    email_null_count = df_copy["email"].isna().sum()
    print("Email missing count:", email_null_count)

    birth_year_null_count = df_copy["birth_year"].isna().sum()
    print("Birth year missing count:", birth_year_null_count)

def unknown_customers_emails(df):
    df_copy = df.copy()

    df_copy["email"] = df_copy["email"].filna('Unknown')

    return df_copy

def clean_birth_year(df):
    df_copy = df.copy()

    current_year = pd.Timestamp.today().year
    print("Today:", current_year)

    min_valid_year = current_year - 100
    max_valid_year = current_year - 14

    is_valid_year = (
        (df_copy["birth_year"] >= min_valid_year) &
        (df_copy["birth_year"] <= max_valid_year) &
        (df_copy["birth_year"] % 1 == 0)
    )

    bad_years = df[df['birth_year'].notna() & ~is_valid_year]
    print(f"False emails: {len(bad_years)}")
    print(bad_years['birth_year'].value_counts().head(10))

    df_copy["birth_year_clean"] = df_copy["birth_year"].where(is_valid_year, pd.NA).astype("Int64")

def signup_date_to_datetime(df):
    df_copy = df.copy()

    df_copy["signup_date"] = pd.to_datetime(df_copy["signup_date"])
    print("Signup date:", df_copy["signup_date"].head(10))
    return df_copy

def summarize_by_category(df):
    summary = (
        df.groupby("category")
        .agg(
            products_count=("product_name", "size"),
            avg_price=("price", "mean"),
            max_price=("price", "max"),
        )
        .sort_values("products_count", ascending=False)
    )

    print("Summary by category:")
    print(summary)

    return summary


def main():
    products = load_dataframe(DATA_PATH / "products.csv")
    customers = load_dataframe(DATA_PATH / "customers.csv")

    inspect_dataframe(products, "products")
    inspect_dataframe(customers, "customers")

    filtering_products_dataframe(products)

    create_margin_column(products)

    normalize_categories(products)

    count_empty_brand(products)

    normalize_customers(customers)

    clean_birth_year(customers)

    signup_date_to_datetime(customers)

    summarize_by_category(products)

if __name__ == "__main__":
    main()