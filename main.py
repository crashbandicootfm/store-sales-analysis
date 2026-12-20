from pathlib import Path

import numpy as np

DATA_PATH = Path('data')


def load_store_sales(path: Path) -> np.ndarray:
    sales = np.load(path / "store_sales.npy")

    print("Shape:", sales.shape)  # (365, 5) - 365 rows, 5 columns
    print("Dimension:", sales.ndim)
    print("Data type:", sales.dtype)
    print("Elements size:", sales.size)
    print("Size in bytes:", sales.nbytes)

    return sales

def load_store_names(path: Path) -> list[str]:
    with open(path / "store_names.txt", "r", encoding="utf-8") as file:
        names = file.read().splitlines()  # splitlines is used to create a list from file

    print("List of stores:", names)

    return names

# Sales in January
def print_sales_january(data: np.ndarray) -> None:
    january_sales = data[:31, 2]  # the 3rd shop has the index 2, january is 31 days

    print("Sales january:", january_sales)
    print("Shape:", january_sales.shape)

# Sales for the last 7 days
def print_sales_last_7_days(data: np.ndarray) -> None:
    last_week_sales = data[-7:, :]  # : - take all shops, -7: last 7 days

    print("Sales last 7 days:", last_week_sales)
    print("Shape:", last_week_sales.shape)

# Sales every 7 days
def print_sales_sunday(data: np.ndarray) -> None:
    sunday_sales = data[::7, :]

    print("Sales sunday:", sunday_sales)
    print("Shape:", sunday_sales.shape)

# Sales on day 100
def print_sales_day_100(data: np.ndarray) -> None:
    day_100_sales = data[100, 0]

    print("Sales day 100:", day_100_sales)
    print("Shape:", np.shape(day_100_sales))

# NaN counts
def print_nan_counts(data: np.ndarray) -> None:
    total_nan_count = np.isnan(data).sum()
    shop_nan_counts = np.isnan(data).sum(axis=0)  # axis=0 - shops (columns)

    print("NaN counts:", total_nan_count)
    print("NaN counts by shop:", shop_nan_counts)

# Find NaN indices
def print_nan_indices(data: np.ndarray) -> None:
    missing_indices = np.argwhere(np.isnan(data))

    print("NaN indices:", missing_indices)

# Calculate statistics
def calculate_sales_statistics(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shop_means = np.nanmean(data, axis=0)
    shop_medians = np.nanmedian(data, axis=0)
    shop_stds = np.nanstd(data, axis=0)
    shop_mins = np.nanmin(data, axis=0)
    shop_maxs = np.nanmax(data, axis=0)

    print("Sales mean:", shop_means)
    print("Sales median:", shop_medians)
    print("Sales std:", shop_stds)
    print("Sales min:", shop_mins)
    print("Sales max:", shop_maxs)

    return shop_means, shop_stds

# Calculate daily mean
def print_daily_mean(data: np.ndarray) -> None:
    daily_averages = np.nanmean(data, axis=1)

    print("Daily mean:", daily_averages)
    print("Shape:", daily_averages.shape)

# Find anomalies
def find_anomalies(
    data: np.ndarray,
    shop_means: np.ndarray,
    shop_stds: np.ndarray,
) -> np.ndarray:
    anomaly_threshold = shop_means + 4 * shop_stds
    print("Threshold:", anomaly_threshold)

    mask = data > anomaly_threshold
    anomaly_indices = np.argwhere(mask)

    print("Indices (day, store):", anomaly_indices)

    return mask

# Clean sales data
def clean_sales_data(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # copy of massive
    cleaned = data.copy()

    # check if the sale is an anomaly or NaN
    valid_data = np.where(
        mask | np.isnan(data),
        np.nan,
        data
    )

    shop_medians = np.nanmedian(valid_data, axis=0)
    print("Store medians:", shop_medians)

    replacement_mask = mask | np.isnan(data)

    cleaned[replacement_mask] = np.broadcast_to(
        shop_medians, cleaned.shape
    )[replacement_mask]

    print("NaN remaining:", np.isnan(cleaned).sum())
    print("Original shape:", data.shape)
    print("Cleaned shape:", cleaned.shape)

    return cleaned

# Create 3-dimensional array
def create_weekly_sales(data: np.ndarray) -> np.ndarray:
    # axis=0 - 52 weeks, axis=1 - 7 days, axis=2 - 5 shops
    weekly = data[:364].reshape(52, 7, 5)

    print("Weekly sales shape:", weekly.shape)

    return weekly

# Calculate mean sales by weekday
def calculate_weekday_mean(data: np.ndarray) -> np.ndarray:
    # mean price by day of the week
    weekday_means = np.mean(data, axis=0)

    print("Weekly mean shape:", weekday_means.shape)
    print("Average sales by weekday:")
    print(weekday_means)

    return weekday_means

# Find strongest weekday
def print_strongest_day(data: np.ndarray) -> None:
    daily_averages = np.mean(data, axis=1)
    strongest_weekday = np.argmax(daily_averages)

    print("Strongest weekday:", strongest_weekday)
    print("Average sales:", daily_averages[strongest_weekday])

# Find strongest weekday for each store
def print_strongest_per_store(data: np.ndarray, shop_names: list[str]) -> None:
    strongest_days = np.argmax(data, axis=0)

    for shop_index, weekday_index in enumerate(strongest_days):
        print(shop_names[shop_index], ":", weekday_index)

# Z-score normalization
def normalize_z_score(data: np.ndarray) -> np.ndarray:
    column_means = np.mean(data, axis=0)
    column_stds = np.std(data, axis=0)

    normalized = (data - column_means) / column_stds

    print("Z-score normalized:")
    print(normalized)

    print("Mean:", np.round(np.mean(normalized, axis=0), 5))
    print("Std:", np.round(np.std(normalized, axis=0), 5))

    return normalized

# Main
def main() -> None:
    store_sales = load_store_sales(DATA_PATH)
    store_names = load_store_names(DATA_PATH)

    print_sales_january(store_sales)
    print_sales_last_7_days(store_sales)
    print_sales_sunday(store_sales)
    print_sales_day_100(store_sales)

    print_nan_counts(store_sales)
    print_nan_indices(store_sales)

    mean_values, std_values = calculate_sales_statistics(store_sales)

    print_daily_mean(store_sales)

    anomaly_mask = find_anomalies(
        store_sales,
        mean_values,
        std_values
    )

    cleaned_data = clean_sales_data(
        store_sales,
        anomaly_mask
    )

    weekly_data = create_weekly_sales(cleaned_data)

    weekday_averages = calculate_weekday_mean(weekly_data)

    print_strongest_day(weekday_averages)
    print_strongest_per_store(weekday_averages, store_names)

    # Normalization
    normalize_z_score(cleaned_data)

if __name__ == "__main__":
    main()