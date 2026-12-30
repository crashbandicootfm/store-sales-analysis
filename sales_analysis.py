from pathlib import Path

import numpy as np

DATA_PATH = Path("data")


def load_store_sales(path: Path) -> np.ndarray:
    """Load the sales array and print its basic properties."""
    sales = np.load(path / "store_sales.npy")

    print("Shape:", sales.shape)  # (365, 5) - 365 rows, 5 columns
    print("Dimension:", sales.ndim)
    print("Data type:", sales.dtype)
    print("Elements size:", sales.size)
    print("Size in bytes:", sales.nbytes)

    return sales


def load_store_names(path: Path) -> list[str]:
    """Read store names from a text file, one name per line."""
    with open(path / "store_names.txt", "r", encoding="utf-8") as file:
        names = file.read().splitlines()  # splitlines is used to create a list from file

    print("List of stores:", names)

    return names


def print_sales_january(data: np.ndarray) -> None:
    """Print January sales of the third shop."""
    january_sales = data[:31, 2]  # the 3rd shop has the index 2, january is 31 days

    print("Sales january:", january_sales)
    print("Shape:", january_sales.shape)


def print_sales_last_7_days(data: np.ndarray) -> None:
    """Print sales of all shops for the last 7 days."""
    last_week_sales = data[-7:, :]  # : - take all shops, -7: last 7 days

    print("Sales last 7 days:", last_week_sales)
    print("Shape:", last_week_sales.shape)


def print_sales_sunday(data: np.ndarray) -> None:
    """Print sales of every 7th day, starting from the first day."""
    sunday_sales = data[::7, :]

    print("Sales sunday:", sunday_sales)
    print("Shape:", sunday_sales.shape)


def print_sales_day_100(data: np.ndarray) -> None:
    """Print sales of the first shop on the day with index 100."""
    day_100_sales = data[100, 0]

    print("Sales day 100:", day_100_sales)
    print("Shape:", np.shape(day_100_sales))


def print_nan_counts(data: np.ndarray) -> None:
    """Print the total number of NaN values and the number per shop."""
    total_nan_count = np.isnan(data).sum()
    shop_nan_counts = np.isnan(data).sum(axis=0)  # axis=0 - shops (columns)

    print("NaN counts:", total_nan_count)
    print("NaN counts by shop:", shop_nan_counts)


def print_nan_indices(data: np.ndarray) -> None:
    """Print the (day, store) indices of all NaN values."""
    missing_indices = np.argwhere(np.isnan(data))

    print("NaN indices:", missing_indices)


def calculate_sales_statistics(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Print per-shop statistics and return the mean and std for anomaly detection."""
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


def print_daily_mean(data: np.ndarray) -> None:
    """Print the mean sales across all shops for each day."""
    daily_averages = np.nanmean(data, axis=1)

    print("Daily mean:", daily_averages)
    print("Shape:", daily_averages.shape)


def find_anomalies(
    data: np.ndarray,
    shop_means: np.ndarray,
    shop_stds: np.ndarray,
) -> np.ndarray:
    """Return a mask of sales above mean + 4 std of the shop."""
    anomaly_threshold = shop_means + 4 * shop_stds
    print("Threshold:", anomaly_threshold)

    mask = data > anomaly_threshold
    anomaly_indices = np.argwhere(mask)

    print("Indices (day, store):", anomaly_indices)

    return mask


def clean_sales_data(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace anomalies and NaN values with the median of the shop."""
    # copy of the array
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


def create_weekly_sales(data: np.ndarray) -> np.ndarray:
    """Reshape daily sales into (52 weeks, 7 days, 5 shops), dropping the last day."""
    # axis=0 - 52 weeks, axis=1 - 7 days, axis=2 - 5 shops
    weekly = data[:364].reshape(52, 7, 5)

    print("Weekly sales shape:", weekly.shape)

    return weekly


def calculate_weekday_mean(data: np.ndarray) -> np.ndarray:
    """Return the mean sales by weekday and shop over all weeks."""
    # mean sales by day of the week
    weekday_means = np.mean(data, axis=0)

    print("Weekly mean shape:", weekday_means.shape)
    print("Average sales by weekday:")
    print(weekday_means)

    return weekday_means


def print_strongest_day(data: np.ndarray) -> None:
    """Print the weekday with the highest average sales across all shops."""
    daily_averages = np.mean(data, axis=1)
    strongest_weekday = np.argmax(daily_averages)

    print("Strongest weekday:", strongest_weekday)
    print("Average sales:", daily_averages[strongest_weekday])


def print_strongest_per_store(data: np.ndarray, shop_names: list[str]) -> None:
    """Print the strongest weekday for each store."""
    strongest_days = np.argmax(data, axis=0)

    for shop_index, weekday_index in enumerate(strongest_days):
        print(shop_names[shop_index], ":", weekday_index)


def normalize_z_score(data: np.ndarray) -> np.ndarray:
    """Normalize the sales of each shop to zero mean and unit std."""
    column_means = np.mean(data, axis=0)
    column_stds = np.std(data, axis=0)

    normalized = (data - column_means) / column_stds

    print("Z-score normalized:")
    print(normalized)

    print("Mean:", np.round(np.mean(normalized, axis=0), 5))
    print("Std:", np.round(np.std(normalized, axis=0), 5))

    return normalized


def main() -> None:
    """Run the whole sales analysis pipeline."""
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