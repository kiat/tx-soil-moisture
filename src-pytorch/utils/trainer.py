"""Training utilities."""

import os
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from io import BytesIO
import numpy as np

from .callbacks import EarlyStopping
from .evaluator import Evaluator


class Trainer:
    """Handles model training loop."""

    def __init__(
        self,
        model,
        criterion,
        device,
        model_name=None,
        log_dir="logs",
        lr=0.001,
        patience=3,
        window_size=None,
        offset=None,
        predictors=None,
        predict_features=None,
        test_station=None,
        plot_every=10,
    ):
        self.model = model.to(device)
        self.plot_every = max(1, int(plot_every))
        self.criterion = criterion
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.early_stopper = EarlyStopping(patience=patience, restore_best_weights=True)
        self.evaluator = Evaluator(criterion, device)
        self.history = {"loss": [], "val_loss": []}

        self.model_name = model_name or type(model).__name__

        # Build organized log directory structure: logs/ws{X}_offset{Y}/{model}/{predictors}_{prediction}
        if window_size is not None and offset is not None:
            run_config = f"test{test_station}_ws{window_size}_offset{offset}" if test_station else f"ws{window_size}_offset{offset}"
            feature_combo = (
                f"{predictors}-{predict_features}"
                if predictors and predict_features
                else "default"
            )
            log_path = os.path.join(log_dir, run_config, self.model_name, feature_combo)
        else:
            # Fallback to simple structure if params not provided
            log_path = os.path.join(log_dir, self.model_name)

        os.makedirs(log_path, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_path)

    def _plot_forecast(
        self, y_true, y_pred, variable_name="Variable", title="Original vs Predicted"
    ):
        """Return a matplotlib Figure comparing true vs predicted values."""
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(y_true, label="Actual", marker="o", markersize=1)
        ax.plot(y_pred, label="Predicted", linestyle="--", marker="x", markersize=1)
        ax.set_title(title + f" ({variable_name})")
        ax.set_xlabel("Time Step")
        ax.set_ylabel(variable_name)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return fig

    def _log_forecast_figure(self, val_loader, variable_name, step):
        """Plot the first validation batch (actual vs predicted) to TensorBoard."""
        self.model.eval()
        with torch.no_grad():
            X_sample, y_sample = next(iter(val_loader))
            X_sample, y_sample = X_sample.to(self.device), y_sample.to(self.device)
            y_pred = self.model(X_sample).detach().cpu().numpy().flatten()
            y_true = y_sample.detach().cpu().numpy().flatten()
        fig = self._plot_forecast(
            y_true,
            y_pred,
            variable_name=variable_name,
            title=f"{self.model_name.upper()} — Epoch {step}",
        )
        self.writer.add_figure("Predicted_vs_Actual", fig, step)  # works headlessly
        plt.close(fig)

    def train_epoch(self, train_loader):
        """Train for one epoch, return average loss."""
        self.model.train()
        # Accumulate on the device: calling loss.item() every step forces a
        # GPU->CPU synchronisation per batch, which stalls the GPU pipeline.
        epoch_loss = torch.zeros((), device=self.device)
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(self.device, non_blocking=True), y_batch.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.detach() * X_batch.size(0)
        return epoch_loss.item() / len(train_loader.dataset)

    def fit(self, train_loader, val_loader, epochs, variable_name="Soil Moisture"):
        """Train model with validation and early stopping."""
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluator.evaluate(self.model, val_loader)
            val_loss = val_metrics["MSE"]

            self.history["loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            print(
                f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            # --- TensorBoard logging ---
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f"Metrics/{k}", v, epoch)

            stop = self.early_stopper(val_loss, self.model)

            # Log a forecast visualisation every `plot_every` epochs and at the
            # end of training. Rendering a matplotlib figure is pure CPU work
            # (~0.5 s) that left the GPU idle when it ran every epoch.
            if (epoch + 1) % self.plot_every == 0 or epoch == epochs - 1 or stop:
                self._log_forecast_figure(val_loader, variable_name, epoch + 1)
            if stop:
                break

        self.writer.flush()
        self.writer.close()

        return self.history
