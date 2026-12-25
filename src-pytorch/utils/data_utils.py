"""Data loading and preprocessing utilities."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)


def make_loader(X, y, batch_size, shuffle, device=None):
    """Build a DataLoader that yields whole batches with a single indexing op.

    The default DataLoader fetches samples one by one and stacks them, which
    costs thousands of tiny kernel launches per epoch. Here a BatchSampler
    hands a list of indices to TensorDataset.__getitem__, so each batch is a
    single advanced-indexing call. When `device` is a CUDA device the tensors
    are moved there once, so `X_batch.to(device)` in the training loop becomes
    a no-op and no host-to-device copy happens per step. If the data does not
    fit in GPU memory the tensors stay on the CPU in pinned memory.
    """
    if device is not None and device.type == "cuda":
        try:
            X, y = X.to(device), y.to(device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("Dataset does not fit in GPU memory; keeping it on the CPU.")
            X, y = X.pin_memory(), y.pin_memory()
    dataset = TensorDataset(X, y)
    base = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    sampler = BatchSampler(base, batch_size=batch_size, drop_last=False)
    # batch_size=None disables automatic batching: the sampler's index lists
    # are passed straight to the dataset, which returns the full batch.
    return DataLoader(dataset, sampler=sampler, batch_size=None)


def prepare_dataloaders(
    stations,
    target_station,
    window_size,
    offset,
    batch_size,
    predictors=None,
    predict_features=None,
    predict_avg=False,
    label_width=1,
    training_stride=1,
    validation_stride=1,
    device=None,
):
    """
    Load, engineer, split, normalize data and create PyTorch DataLoaders.

    `device`: if a CUDA device is given, the windowed tensors are kept on the
    GPU (see make_loader), which removes the per-batch host-to-device copy.

    Returns: (train_loader, val_loader, test_loader, all_features, input_dim, data_shape)
        where data_shape is a dict with keys: 'batch_size', 'time_steps', 'num_features'
    """
    # Import or define placeholder data helpers
    try:
        from core.data_helpers import (
            read_and_process_csvs,
            engineer_features,
            split_and_stack_data,
            normalize_features,
            fit_scaler,
            data_to_X_y,
        )
    except ImportError:
        print("Warning: 'core' module not found. Using placeholder data functions.")

        def read_and_process_csvs():
            return {
                f"Station{i+1}": pd.DataFrame(
                    np.random.rand(100, 6),
                    columns=["SWC_20", "T_20", "Ppt", "Tair", "Wx", "Wy"],
                )
                for i in range(6)
            }

        def engineer_features(dfs):
            return dfs

        def split_and_stack_data(dfs, test_station_name):
            return dfs, dfs[test_station_name], dfs[test_station_name]

        def normalize_features(df, features, scaler):
            return df, None

        def data_to_X_y(
            df,
            window,
            offset,
        ):
            return np.random.rand(50, window, len(df.columns)), np.random.rand(50)

    # --- Feature Setup ---
    # Set to predict daily averages if specified
    labels_list = predict_features.split(",") if predict_features else ["SWC_20"]
    if predict_avg:
        labels_list = [f"{label}_daily_avg" for label in labels_list]

    predictors = (
        predictors.split(",")
        if predictors
        else ["SWC_20", "T_20", "Ppt", "Tair", "Wx", "Wy"]
    )

    # Combine all features for data loading (predictors + labels)
    # We need both in the dataframe, but X will only use predictors
    all_features = list(predictors)
    for label in labels_list:
        if label not in all_features:
            all_features.append(label)
    all_features = np.array(all_features)

    # Find indices for predictors (for X) and labels (for y) in all_features
    predictor_indices = [int(np.where(all_features == f)[0][0]) for f in predictors]
    label_indices = [int(np.where(all_features == f)[0][0]) for f in labels_list]

    # Load and process data
    raw_dfs = read_and_process_csvs()
    engineered_dfs = engineer_features(
        raw_dfs, daily_average=predict_avg, predict_features=predict_features.split(",")
    )
    train_dfs, val_dfs, test_df = split_and_stack_data(
        engineered_dfs, test_station_name=target_station
    )

    # Smallest segment that yields at least one (window, label) pair
    min_len = window_size + offset + label_width

    def keep_long_enough(dfs, name):
        kept = [d for d in dfs if len(d) >= min_len]
        if len(kept) < len(dfs):
            print(
                f"Skipping {len(dfs) - len(kept)} {name} segment(s) shorter than {min_len} rows"
            )
        if not kept:
            raise ValueError(f"No {name} data available for window/offset settings")
        return kept

    train_dfs = keep_long_enough(train_dfs, "training")
    val_dfs = keep_long_enough(val_dfs, "validation")
    if len(test_df) < min_len:
        raise ValueError(
            f"Target station {target_station} has only {len(test_df)} test rows "
            f"(need at least {min_len} for window_size={window_size}, offset={offset})"
        )

    # One scaler fitted on the training data of all stations, applied to val/test
    data_scaler = fit_scaler(train_dfs, all_features)

    # Prepare training set (all stations except target)
    train_data_x, train_data_y = [], []
    for df in train_dfs:
        scaled_train, _ = normalize_features(df, all_features, scaler=data_scaler)
        X_train_part, y_train_part = data_to_X_y(
            scaled_train,
            window_size,
            offset,
            label_width,
            label_indices,
            predictor_indices,
        )

        X_train_part = X_train_part[::training_stride]
        y_train_part = y_train_part[::training_stride]

        train_data_x.append(X_train_part)
        train_data_y.append(y_train_part)
    X_train = np.concatenate(train_data_x, axis=0)
    y_train = np.concatenate(train_data_y, axis=0)

    # Prepare validation set
    val_data_x, val_data_y = [], []
    for df in val_dfs:
        scaled, _ = normalize_features(df, all_features, scaler=data_scaler)
        X_part, y_part = data_to_X_y(
            scaled, window_size, offset, label_width, label_indices, predictor_indices
        )
        X_part = X_part[::validation_stride]
        y_part = y_part[::validation_stride]
        val_data_x.append(X_part)
        val_data_y.append(y_part)
    X_val = np.concatenate(val_data_x, axis=0)
    y_val = np.concatenate(val_data_y, axis=0)

    # Prepare test set
    scaled_test, _ = normalize_features(test_df, all_features, scaler=data_scaler)
    X_test, y_test = data_to_X_y(
        scaled_test, window_size, offset, label_width, label_indices, predictor_indices
    )

    # Squeeze label_width dimension if it's 1 to get shape (samples, num_labels)
    if label_width == 1:
        y_train = y_train.squeeze(1)
        y_val = y_val.squeeze(1)
        y_test = y_test.squeeze(1)

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    # Create DataLoaders (GPU-resident when a CUDA device is given)
    train_loader = make_loader(X_train_t, y_train_t, batch_size, shuffle=True, device=device)
    val_loader = make_loader(X_val_t, y_val_t, batch_size, shuffle=False, device=device)
    test_loader = make_loader(X_test_t, y_test_t, batch_size, shuffle=False, device=device)

    # input_dim should be the actual number of features in the input data, not all_features length
    input_dim = X_train_t.shape[2]

    # Calculate output dimension (number of features to predict)
    output_dim = y_train_t.shape[1] if len(y_train_t.shape) > 1 else 1

    # Data shape info for special models (e.g., ILSTM_Soil)
    data_shape = {
        "batch_size": X_train_t.shape[0],
        "time_steps": X_train_t.shape[1],
        "num_features": X_train_t.shape[2],
        "output_dim": output_dim,
    }

    return train_loader, val_loader, test_loader, all_features, input_dim, data_shape


def get_output_helpers():
    """Get or define evaluation output helper functions."""
    try:
        from core.evaluation_helpers import (
            write_loss_history_to_csv,
            write_model_results_to_csv,
        )

        return write_loss_history_to_csv, write_model_results_to_csv
    except ImportError:

        def write_loss_history_to_csv(*args):
            pass

        def write_model_results_to_csv(
            station, model_name, ws, offset, perf, features, labels
        ):
            print(f"DUMMY_WRITE: Writing results for {model_name}...")
            print(
                f"  -> MSE: {perf.get('MSE', 'N/A')}, CORR: {perf.get('CORR', 'N/A')}"
            )

        return write_loss_history_to_csv, write_model_results_to_csv
