from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from matplotlib.ticker import FuncFormatter

from merge_tables import build_master_table

CHARTS_PATH = Path(__file__).resolve().parent / "charts"

COMPLETED_STATUS = "completed"
PROBLEM_STATUSES = ["cancelled", "returned"]

BASE_YEAR = 2023
COMPARE_YEAR = 2024
TOP_N = 10

ABC_A_LIMIT = 0.80
ABC_B_LIMIT = 0.95

AGE_BINS = [0, 25, 35, 45, 55, np.inf]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55+"]

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# categorical palette in fixed order (validated on a white surface) and text inks
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"

REQUIRED_COLUMNS = [
    "order_id", "product_id", "customer_id", "order_date", "status", "payment_method",
    "quantity", "price", "cost", "category", "product_name",
    "name", "city", "country", "signup_date", "birth_year_clean",
]


def print_section(title: str) -> None:
    """Print a visible header of an analysis block."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_columns(df: pd.DataFrame) -> None:
    """Stop with a clear message if the merged table has no column the analysis needs."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise KeyError(f"Missing columns: {missing}. Available columns: {list(df.columns)}")


def add_item_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """Add revenue and profit of each order item."""
    result = df.assign(
        revenue=df["quantity"] * df["price"],
        profit=df["quantity"] * (df["price"] - df["cost"]),
    )

    print(result[["order_id", "quantity", "price", "cost", "revenue", "profit"]].head())

    return result


def select_completed_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only items of completed orders; all other statuses are not revenue."""
    print("Items by order status:")
    print(df["status"].value_counts(dropna=False))

    if COMPLETED_STATUS not in set(df["status"]):
        raise ValueError(f"Status '{COMPLETED_STATUS}' not found, change COMPLETED_STATUS")

    sales = df[df["status"] == COMPLETED_STATUS]
    print("Completed items:", len(sales), "of", len(df))

    return sales


# D2. Revenue
def summarize_revenue(sales: pd.DataFrame) -> None:
    """Print total revenue, completed orders and the average check per order."""
    order_revenue = sales.groupby("order_id")["revenue"].sum()  # one value per order, not per item

    print("Total revenue:", round(sales["revenue"].sum(), 2))
    print("Total profit:", round(sales["profit"].sum(), 2))
    print("Completed orders:", sales["order_id"].nunique())
    print("Average check (per order):", round(order_revenue.mean(), 2))
    print("Average revenue per item (NOT the check):", round(sales["revenue"].mean(), 2))


# D3. Categories
def analyze_categories(sales: pd.DataFrame) -> pd.DataFrame:
    """Revenue, profit, margin and revenue share of each category."""
    summary = (
        sales.groupby("category")
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .assign(
            margin=lambda table: table["profit"] / table["revenue"],
            revenue_share=lambda table: table["revenue"] / table["revenue"].sum(),
        )
        .sort_values("revenue", ascending=False)
    )

    print(summary.round(3))

    top_revenue = summary["revenue"].idxmax()
    top_margin = summary["margin"].idxmax()
    print("Most revenue:", top_revenue)
    print("Highest margin:", top_margin)
    print("Same category:", top_revenue == top_margin)

    return summary


# D4. Monthly revenue
def revenue_by_month_groupby(sales: pd.DataFrame) -> pd.Series:
    """Monthly revenue with groupby on a monthly period."""
    by_period = sales.groupby(sales["order_date"].dt.to_period("M"))["revenue"].sum()
    by_period.index = by_period.index.to_timestamp()  # month start, same as resample("MS")

    return by_period


def revenue_by_month_resample(sales: pd.DataFrame) -> pd.Series:
    """Monthly revenue with resample (months without sales become 0)."""
    return sales.set_index("order_date")["revenue"].resample("MS").sum()


def compare_monthly_revenue(by_groupby: pd.Series, by_resample: pd.Series) -> None:
    """Check that both ways give the same monthly revenue."""
    empty_months = by_resample.index.difference(by_groupby.index)
    aligned = by_groupby.reindex(by_resample.index, fill_value=0)

    print("Months:", len(by_groupby), "(groupby),", len(by_resample), "(resample)")
    print("Months without sales (only in resample, value 0):", list(empty_months.strftime("%Y-%m")))
    print("Same values:", np.allclose(aligned, by_resample))


def build_month_category_pivot(sales: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: rows are months, columns are categories, values are revenue."""
    month = sales["order_date"].dt.to_period("M")

    pivot = sales.pivot_table(
        index=month,
        columns="category",
        values="revenue",
        aggfunc="sum",
        fill_value=0,
    )
    pivot.index = pivot.index.to_timestamp()
    pivot.index.name = "month"

    return pivot


def fold_into_other(pivot: pd.DataFrame, max_series: int) -> pd.DataFrame:
    """Keep the biggest columns and fold the rest into 'other' (the palette has a fixed number of colors)."""
    if pivot.shape[1] <= max_series:
        return pivot

    totals = pivot.sum().sort_values(ascending=False)
    kept_columns = totals.index[: max_series - 1]

    return pivot[kept_columns].assign(other=pivot.drop(columns=kept_columns).sum(axis=1))


def spread_label_positions(values: list[float], min_gap: float) -> list[float]:
    """Move end labels apart vertically so that they do not overlap."""
    positions = list(values)
    order = sorted(range(len(values)), key=lambda index: values[index])

    for previous, current in zip(order, order[1:]):
        positions[current] = max(values[current], positions[previous] + min_gap)

    return positions


def plot_monthly_revenue(pivot: pd.DataFrame, path: Path) -> None:
    """Draw monthly revenue by category as a line chart and save it as PNG."""
    plot_data = fold_into_other(pivot, len(SERIES_COLORS))

    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    for column, color in zip(plot_data.columns, SERIES_COLORS):
        ax.plot(plot_data.index, plot_data[column], color=color, linewidth=2, label=column)

    # direct labels at the line ends, in text ink, spread so they do not collide
    last_date = plot_data.index[-1]
    value_range = float(plot_data.to_numpy().max() - plot_data.to_numpy().min())
    label_positions = spread_label_positions(plot_data.iloc[-1].tolist(), min_gap=0.045 * value_range)

    for column, position in zip(plot_data.columns, label_positions):
        ax.annotate(
            column,
            xy=(last_date, position),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )

    ax.set_xlim(plot_data.index[0], last_date + (last_date - plot_data.index[0]) * 0.12)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))

    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)

    ax.set_title("Monthly revenue by category", loc="left", color=TEXT_PRIMARY, fontsize=13)
    ax.set_ylabel("Revenue", color=TEXT_SECONDARY)

    if plot_data.shape[1] >= 2:
        ax.legend(frameon=False, ncol=plot_data.shape[1], loc="upper left", labelcolor=TEXT_SECONDARY, fontsize=9)

    fig.autofmt_xdate()

    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Chart saved:", path)


# D5. Customers and cities
def analyze_top_customers(sales: pd.DataFrame) -> pd.DataFrame:
    """Top customers by revenue with name and city."""
    top_customers = (
        sales.groupby("customer_id")
        .agg(
            name=("name", "first"),
            city=("city", "first"),
            country=("country", "first"),
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
        )
        .nlargest(TOP_N, "revenue")
    )

    print(top_customers.round(2))

    return top_customers


def summarize_geography(sales: pd.DataFrame, level: list[str]) -> pd.DataFrame:
    """Revenue, orders, customers and revenue per customer for countries or cities."""
    summary = (
        sales.groupby(level)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .assign(revenue_per_customer=lambda table: table["revenue"] / table["customers"])
        .sort_values("revenue", ascending=False)
    )

    print(summary.round(2).head(TOP_N))
    print("Top by total revenue:", summary["revenue"].idxmax())
    print("Top by revenue per customer:", summary["revenue_per_customer"].idxmax())

    return summary


# D6. Customer behavior
def analyze_customer_behavior(sales: pd.DataFrame) -> None:
    """Orders per customer, share of repeat buyers and time between the first and second order."""
    orders = sales.drop_duplicates("order_id")[["order_id", "customer_id", "order_date"]]

    orders_per_customer = orders.groupby("customer_id")["order_id"].nunique()
    print("Customers by number of orders:")
    print(orders_per_customer.value_counts().sort_index())

    repeat_share = (orders_per_customer >= 2).mean()
    print("Repeat buyers (2+ orders):", f"{repeat_share:.1%}")

    ordered = orders.sort_values(["customer_id", "order_date", "order_id"])
    by_customer = ordered.groupby("customer_id")
    ordered = ordered.assign(
        order_number=by_customer.cumcount() + 1,
        days_since_previous=by_customer["order_date"].diff().dt.days,
    )

    second_orders = ordered.loc[ordered["order_number"] == 2, "days_since_previous"]
    print("Days between the first and second order, mean:", round(second_orders.mean(), 1))
    print("Days between the first and second order, median:", second_orders.median())


# D7. Cancellations and returns
def analyze_cancellations(merged: pd.DataFrame) -> None:
    """Shares of order statuses by category, payment method and country (all statuses)."""
    orders = merged.drop_duplicates("order_id")

    # category is a property of an item, payment method and country - of an order
    dimensions = {"category": merged, "payment_method": orders, "country": orders}

    for dimension, source in dimensions.items():
        shares = pd.crosstab(source[dimension], source["status"], normalize="index")
        problems = shares.reindex(columns=PROBLEM_STATUSES, fill_value=0)
        problems = problems.assign(problem_total=problems.sum(axis=1))

        print(f"Status shares by {dimension}, %:")
        print((shares * 100).round(1))
        print(f"Worst {dimension}:", problems["problem_total"].idxmax(), f"({problems['problem_total'].max():.1%})")
        print()


# D8. Time series
def analyze_time_series(sales: pd.DataFrame) -> None:
    """Month-over-month growth, rolling mean, year-over-year comparison and weekday averages."""
    monthly = revenue_by_month_resample(sales)

    trend = pd.DataFrame(
        {
            "revenue": monthly,
            "mom_pct": monthly.pct_change() * 100,
            "rolling_3m": monthly.rolling(3).mean(),
        }
    )
    print(trend.round(1))

    by_year = (
        monthly.to_frame("revenue")
        .assign(year=lambda table: table.index.year, month=lambda table: table.index.month)
        .pivot(index="month", columns="year", values="revenue")
    )
    by_year["yoy_pct"] = (by_year[COMPARE_YEAR] / by_year[BASE_YEAR] - 1) * 100
    print(f"Same months, {COMPARE_YEAR} vs {BASE_YEAR}:")
    print(by_year.round(1))

    daily = sales.set_index("order_date")["revenue"].resample("D").sum()  # days without sales are 0
    weekday_mean = daily.groupby(daily.index.day_name()).mean().reindex(WEEKDAYS)
    print("Average daily revenue by weekday:")
    print(weekday_mean.round(1))


def analyze_growth_drivers(sales: pd.DataFrame) -> None:
    """Check what stands behind the growth: more customers or more revenue per customer."""
    with_years = sales.assign(
        order_year=sales["order_date"].dt.year,
        signup_year=sales["signup_date"].dt.year,
    )

    yearly = (
        with_years.groupby("order_year")
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            active_customers=("customer_id", "nunique"),
        )
        .assign(
            avg_check=lambda table: table["revenue"] / table["orders"],
            orders_per_customer=lambda table: table["orders"] / table["active_customers"],
            revenue_per_customer=lambda table: table["revenue"] / table["active_customers"],
        )
    )

    same_year_signups = with_years[with_years["signup_year"] == with_years["order_year"]]
    revenue_from_new = same_year_signups.groupby("order_year")["revenue"].sum().reindex(yearly.index, fill_value=0)
    yearly["share_from_customers_signed_up_that_year"] = revenue_from_new / yearly["revenue"]

    print("Yearly summary:")
    print(yearly.round(2))

    print("Revenue by signup year (rows) and order year (columns):")
    print(
        with_years.pivot_table(
            index="signup_year",
            columns="order_year",
            values="revenue",
            aggfunc="sum",
            fill_value=0,
        ).round(0)
    )

    print("Buying customers by signup year:")
    print(sales.drop_duplicates("customer_id").groupby(sales["signup_date"].dt.year).size())


# D9. ABC analysis
def abc_analysis(sales: pd.DataFrame) -> pd.DataFrame:
    """Classify products into A, B and C by cumulative revenue share."""
    products = (
        sales.groupby(["product_id", "product_name"])["revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    products["cum_share"] = (products["revenue"].cumsum() / products["revenue"].sum()).clip(upper=1.0)
    products["abc_class"] = pd.cut(
        products["cum_share"],
        bins=[0, ABC_A_LIMIT, ABC_B_LIMIT, 1.0],
        labels=["A", "B", "C"],
        include_lowest=True,
    )

    summary = (
        products.groupby("abc_class", observed=True)
        .agg(products=("product_id", "count"), revenue=("revenue", "sum"))
        .assign(
            products_share=lambda table: table["products"] / table["products"].sum(),
            revenue_share=lambda table: table["revenue"] / table["revenue"].sum(),
        )
    )

    print(summary.round(3))

    return products


# D10. Age groups
def analyze_age_groups(sales: pd.DataFrame) -> pd.DataFrame:
    """Revenue and average check by customer age group, with a rough confidence interval."""
    reference_year = sales["order_date"].dt.year.max()  # age is fixed per customer: as of the last year in data
    age = (reference_year - sales["birth_year_clean"]).astype("float64")

    age_group = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False)
    age_group = age_group.cat.add_categories("unknown").fillna("unknown")

    with_group = sales.assign(age_group=age_group)

    orders = with_group.groupby("order_id").agg(
        revenue=("revenue", "sum"),
        age_group=("age_group", "first"),
    )

    check_stats = orders.groupby("age_group", observed=True)["revenue"].agg(
        orders="count", avg_check="mean", std="std"
    )
    check_stats["avg_check_ci95"] = 1.96 * check_stats["std"] / np.sqrt(check_stats["orders"])

    totals = with_group.groupby("age_group", observed=True).agg(
        revenue=("revenue", "sum"),
        customers=("customer_id", "nunique"),
    )

    summary = totals.join(check_stats[["orders", "avg_check", "avg_check_ci95"]])
    print(summary.round(2))

    return summary


def main() -> None:
    """Run the whole sales analysis."""
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    merged = build_master_table()
    check_columns(merged)
    merged = add_item_amounts(merged)
    sales = select_completed_sales(merged)

    print_section("Revenue")
    summarize_revenue(sales)

    print_section("Categories")
    analyze_categories(sales)

    print_section("Revenue by month")
    by_groupby = revenue_by_month_groupby(sales)
    by_resample = revenue_by_month_resample(sales)
    compare_monthly_revenue(by_groupby, by_resample)

    pivot = build_month_category_pivot(sales)
    print(pivot.round(0))
    plot_monthly_revenue(pivot, CHARTS_PATH / "monthly_revenue_by_category.png")

    print_section("Top customers and geography")
    analyze_top_customers(sales)
    print("--- by country")
    summarize_geography(sales, ["country"])
    print("--- by city")
    summarize_geography(sales, ["country", "city"])

    print_section("Customer behavior")
    analyze_customer_behavior(sales)

    print_section("Cancellations and returns (all statuses)")
    analyze_cancellations(merged)

    print_section("Time series")
    analyze_time_series(sales)
    analyze_growth_drivers(sales)

    print_section("ABC analysis")
    abc_analysis(sales)

    print_section("Age groups")
    analyze_age_groups(sales)


if __name__ == "__main__":
    main()