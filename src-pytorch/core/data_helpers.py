import pandas as pd
import numpy as np
import os
import matplotlib

matplotlib.use("Agg")  # Use non-GUI backend before importing pyplot
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler


# TxSON33 parquet (symlinked next to main.py): hourly rows for 33 stations
DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "TxSON33_modeling_complete.parquet",
)

# Only these columns are read from the parquet (it has 34 columns in total)
PARQUET_COLUMNS = [
    "Station",
    "Timestamp",
    "SWC_5",
    "SWC_10",
    "SWC_20",
    "SWC_50",
    "T_5",
    "T_10",
    "T_20",
    "T_50",
    "Tair",
    "RH",
    "Srad",
    "Wind speed",
    "Wind direction",
    "Ppt",
]


def _station_sort_key(name):
    """CB01 -> 1, FD02 -> 2, ... so station numbers follow the ID suffix."""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return (int(digits) if digits else 10**6, str(name))


def get_station_names():
    """Station IDs in the parquet ordered by station number (CB01, FD02, ...)."""
    names = pd.read_parquet(DATA_PATH, columns=["Station"])["Station"].unique()
    return sorted((str(n) for n in names), key=_station_sort_key)


# Read and process the parquet file
def read_and_process_csvs():
    """Reads the TxSON33 parquet, returns dict {station_id: cleaned DataFrame}.

    (Name kept for compatibility with the rest of the code base.)
    """
    print(f"Reading parquet: {DATA_PATH}")
    all_df = pd.read_parquet(DATA_PATH, columns=PARQUET_COLUMNS)
    all_df.columns = all_df.columns.str.replace(" ", "")  # Clean column names
    all_df["Station"] = all_df["Station"].astype(str)
    all_df["Timestamp"] = pd.to_datetime(all_df["Timestamp"], errors="coerce")
    all_df = all_df.rename(columns={"Timestamp": "Date"})

    value_cols = [c for c in all_df.columns if c not in ("Station", "Date")]
    all_df[value_cols] = all_df[value_cols].astype(float)

    dfs = {}
    for station_name, df in all_df.groupby("Station", sort=False):
        df = df.drop(columns="Station").sort_values("Date").set_index("Date")
        # Rows are expected to be consecutive hours; windows would silently span gaps otherwise
        n_gaps = int((df.index.to_series().diff().dropna() != pd.Timedelta("1h")).sum())
        if n_gaps:
            print(f"Warning: {station_name} has {n_gaps} non-hourly gaps in its timestamps")
        dfs[station_name] = df

    ordered = {k: dfs[k] for k in sorted(dfs, key=_station_sort_key)}
    print(f"Loaded {len(ordered)} stations")
    return ordered


# Feature engineering
def engineer_features(dfs, daily_average=False, predict_features=[]):
    """Applies feature engineering and returns new dict of engineered DataFrames"""
    engineered_dfs = {}
    for station_name, df in dfs.items():
        print(f"Engineering features for {station_name}")

        # precipitation
        # --- precipitation fixes ---
        df["Ppt"] = df["Ppt"].fillna(0.0)
        df["Ppt_RainFlag"] = (df["Ppt"] > 0).astype(int)
        df["Ppt_log"] = np.log1p(df["Ppt"])
        df["Ppt_3h_sum"] = df["Ppt"].rolling(3, min_periods=1).sum()
        df["Ppt_24h_sum"] = df["Ppt"].rolling(24, min_periods=1).sum()
        # time‑since‑rain:
        hours_since = []
        count = 0
        for v in df["Ppt"]:
            count = 0 if v > 0 else count + 1
            hours_since.append(count)
        df["HoursSinceRain"] = hours_since

        # Wind features
        if "Windspeed" in df and "Winddirection" in df:
            wv = df.pop("Windspeed")
            wd_rad = df.pop("Winddirection") * np.pi / 180
            max_wv = np.max(wv)
            df["Wx"] = wv * np.cos(wd_rad)
            df["Wy"] = wv * np.sin(wd_rad)
            df["max_Wx"] = max_wv * np.cos(wd_rad)
            df["max_Wy"] = max_wv * np.sin(wd_rad)
        else:
            print(f"Skipping wind features for {station_name} (columns missing)")

        # Time features
        timestamp_s = np.asarray(
            (df.index - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        )
        day, year, month = 86400, 86400 * 365.2425, 86400 * 30.4167
        df["DaySin"] = np.sin(timestamp_s * (2 * np.pi / day))
        df["DayCos"] = np.cos(timestamp_s * (2 * np.pi / day))
        df["YearSin"] = np.sin(timestamp_s * (2 * np.pi / year))
        df["YearCos"] = np.cos(timestamp_s * (2 * np.pi / year))
        df["MonthSin"] = np.sin(timestamp_s * (2 * np.pi / month))
        df["MonthCos"] = np.cos(timestamp_s * (2 * np.pi / month))

        df["Date"] = df.index  # Keep 'Date' column if needed

        # Daily mean for soil moisture
        if daily_average:
            for pred_feature in predict_features:
                if pred_feature in df.columns:
                    daily_mean = df[pred_feature].resample("D").transform("mean")
                    df[f"{pred_feature}_daily_avg"] = daily_mean

        engineered_dfs[station_name] = df
    return engineered_dfs


# Normalize features
def normalize_features(df, features, scaler=None):
    """Scale features to [0, 1] (sin/cos features are left as they are).

    If `scaler` is None a new MinMaxScaler is fitted on `df`; if a scaler is
    passed it is only applied (so validation/test use the training min/max).
    """
    fit = scaler is None
    if fit:
        scaler = MinMaxScaler()
    # Identify features to scale and not to scale
    no_scale_features = [feat for feat in features if "sin" in feat or "cos" in feat]
    scale_features = [feat for feat in features if feat not in no_scale_features]

    # Reset index to avoid issues with scaling
    df = df.reset_index(drop=True)

    # Scale the features
    if fit:
        scaled_data = scaler.fit_transform(df[scale_features])
    else:
        scaled_data = scaler.transform(df[scale_features])
    scaled_df = pd.DataFrame(scaled_data, columns=scale_features)

    scaled_df = pd.concat([scaled_df, df[no_scale_features]], axis=1)

    scaled_df = scaled_df[features]

    return scaled_df.to_numpy(), scaler


def fit_scaler(dfs, features):
    """Fit one MinMaxScaler on the training data of all stations combined."""
    scale_features = [f for f in features if "sin" not in f and "cos" not in f]
    scaler = MinMaxScaler()
    scaler.fit(pd.concat([d[scale_features] for d in dfs], ignore_index=True))
    return scaler


###########################################

# Convert data to X and y windows with offset


def data_to_X_y(
    data, window_size, offset, label_width, label_columns, predictor_columns=None
):
    """
    Create windowed X and y arrays from time series data.

    Args:
        data: Full dataset with all features (predictors + labels)
        window_size: Number of timesteps in input window
        offset: Number of timesteps between end of X and start of y
        label_width: Number of timesteps to predict (usually 1)
        label_columns: Indices of columns to extract for y (prediction targets)
        predictor_columns: Indices of columns to extract for X (input features).
                          If None, uses all columns (old behavior)

    Returns:
        X: Input windows (samples, window_size, num_predictors)
        y: Target values (samples, label_width, num_labels)
    """
    # Calculate the number of rows for X and y
    rows = len(data) - window_size - (offset - 1) - label_width + 1

    # Create full windowed view
    X_full = np.lib.stride_tricks.sliding_window_view(
        data, (window_size, data.shape[1])
    )[:rows, 0]

    # Extract only predictor columns for X if specified
    if predictor_columns is not None:
        X = X_full[:, :, predictor_columns]
    else:
        X = X_full

    # Extract y from label columns
    y = np.lib.stride_tricks.sliding_window_view(
        data[window_size + offset - 1 :], (label_width, data.shape[1])
    )[:, 0, :]
    y = y[:, :, label_columns]

    return X, y


# Split data into train, validation, and test sets
# Target station: test set is its data from 2020-01-01 onward.
# All other stations: training set is data up to 2018-12-31, validation set is 2019.
# Stations with no data in a period (e.g. stations installed after 2018) simply
# contribute nothing to that set.
TRAIN_END = "2018-12-31 23:59:59"
VAL_START = "2019-01-01 00:00:00"
VAL_END = "2019-12-31 23:59:59"
TEST_START = "2020-01-01 00:00:00"


def split_and_stack_data(dfs, test_station_name="CB06", remove_met=False):
    if test_station_name not in dfs:
        raise ValueError(
            f"Target station {test_station_name} not found. Available: {list(dfs)}"
        )

    if remove_met:
        for key in dfs.keys():
            dfs[key] = dfs[key][["SWC_5", "SWC_10", "SWC_20", "SWC_50"]]

    # Get a clean copy of the target station data
    test_station_data = dfs[test_station_name].copy()

    train_val_stations = [k for k in dfs.keys() if k != test_station_name]

    # Split train/val for all other stations
    train_dfs, val_dfs = [], []
    for k in train_val_stations:
        df = dfs[k]
        tr = df.loc[:TRAIN_END]
        va = df.loc[VAL_START:VAL_END]
        if len(tr):
            train_dfs.append(tr)
        if len(va):
            val_dfs.append(va)

    test_df = test_station_data.loc[TEST_START:]
    print(
        f"Train stations: {len(train_dfs)} | Val stations: {len(val_dfs)} | "
        f"Test station: {test_station_name}"
    )
    if len(test_df):
        print("TEST DF:", test_df["Date"].min(), "to", test_df["Date"].max())

    return train_dfs, val_dfs, test_df


# Methods for visualizing the data splits, using the --visualize flag in main


def plot_split_timeline(
    train_df, val_df, test_df, feature, save_dir="results/data_splits/"
):
    os.makedirs(save_dir, exist_ok=True)  # Ensure folder exists

    save_path = os.path.join(save_dir, f"split_{feature}.png")  # Dynamic file name

    plt.figure(figsize=(15, 5))
    plt.plot(train_df.index, train_df[feature], label="Train", color="blue", alpha=0.6)
    plt.plot(val_df.index, val_df[feature], label="Val", color="orange", alpha=0.8)
    plt.plot(test_df.index, test_df[feature], label="Test", color="green", alpha=0.8)
    plt.title(f"{feature} Over Time — Train/Val/Test Split")
    plt.xlabel("Date")
    plt.ylabel(feature)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved visualization to {save_path}")
    plt.close()
    return


def concatenate_with_gaps(dfs):
    gap = pd.DataFrame(
        {col: [np.nan] for col in dfs[0].columns}, index=[pd.Timestamp("2099-01-01")]
    )
    spaced = []
    for df in dfs:
        spaced.append(df)
        spaced.append(gap)
    return pd.concat(spaced)
