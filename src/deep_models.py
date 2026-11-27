"""Optional deep models (PyTorch): a 1D-CNN and an LSTM over the raw window sequences.

PyTorch is OPTIONAL and imported lazily, so importing this module never needs it. Use
deep_skip_reason(cfg) to learn whether the deep model can run and why not. Training runs on
the CPU only: slower than a GPU, but repeatable for a given seed (rule R8).
Deep models are not cross-validated (cost): they are evaluated on the validation pool and the test set.
"""
from __future__ import annotations

import copy
import io
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import NotFittedError

from src import config

logger = logging.getLogger(__name__)

_PREDICT_CHUNK = 4096  # rows per forward pass at prediction time, to bound memory


# ---------------------------------------------------------------- lazy torch access
def _import_torch():
    """Import torch lazily; raise an ImportError that says what to do if it is missing."""
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise ImportError(
            "PyTorch is not installed, so the optional deep model cannot run. "
            "Set deep.enabled: false in config.yaml, or install PyTorch from https://pytorch.org."
        ) from error
    return torch, nn


def deep_skip_reason(cfg: dict) -> str | None:
    """None when the deep model can run; otherwise a one-line reason it must be skipped."""
    if not cfg["deep"]["enabled"]:
        return "deep.enabled is false in config.yaml"
    try:
        _import_torch()
    except ImportError as error:
        return str(error)
    return None


def _build_network(kind: str, n_features: int, window_size: int):
    """Create an untrained network. Input is [batch, window, features]; output is [batch, 1]."""
    _, nn = _import_torch()
    if kind == "cnn":
        # Two convolutions slide over TIME (the features are the channels), then a small dense head.
        return nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * window_size, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
    if kind == "lstm":
        class LastStepLSTM(nn.Module):
            """Read the window step by step and predict from the final hidden state."""

            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(n_features, 64, batch_first=True)
                self.head = nn.Linear(64, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        return LastStepLSTM()
    raise ValueError(f"Unknown deep model type {kind!r}; choose one of {config.DEEP_TYPES}.")


# ---------------------------------------------------------------- the regressor
class DeepRegressor:
    """A 1D-CNN or LSTM regressor with early stopping on the validation windows you pass in.

    Labels are standardised with the TRAINING labels' mean and std inside fit() and un-standardised
    in predict(), so predictions come back in cycles (raw, not clipped to the RUL cap).
    best_epoch_index is zero-based; best_epochs = best_epoch_index + 1 is the epoch COUNT.
    """

    def __init__(self, cfg: dict) -> None:
        deep = cfg["deep"]
        if deep["type"] not in config.DEEP_TYPES:
            raise ValueError(f"deep.type must be one of {config.DEEP_TYPES}, got {deep['type']!r}")
        for key in ("epochs", "batch_size", "patience"):
            if int(deep[key]) < 1:
                raise ValueError(f"deep.{key} must be >= 1, got {deep[key]!r}")
        self.model_type: str = deep["type"]
        self.epochs = int(deep["epochs"])
        self.batch_size = int(deep["batch_size"])
        self.lr = float(deep["lr"])
        self.patience = int(deep["patience"])
        self.seed = int(cfg["seed"])
        self.n_features_: int | None = None
        self.window_size_: int | None = None
        self.y_mean_: float | None = None
        self.y_std_: float | None = None
        self.best_epoch_index: int | None = None
        self.history_: list[dict] = []
        self._network = None

    # ------------------------------------------------------------ helpers
    @property
    def best_epochs(self) -> int:
        """Number of epochs up to and including the best one (best_epoch_index + 1)."""
        if self.best_epoch_index is None:
            raise NotFittedError("DeepRegressor is not fitted yet: call fit() first.")
        return self.best_epoch_index + 1

    @staticmethod
    def _check_sequences(x_seq, name: str) -> np.ndarray:
        """Return x_seq as a float array of shape [n, window, features], or raise ValueError."""
        x = np.asarray(x_seq, dtype=float)
        if x.ndim != 3 or len(x) == 0:
            raise ValueError(f"{name} must have shape [n_windows, window, n_features] with n_windows > 0, got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} contains NaN or infinite values.")
        return x

    def _forward_input(self, tensor):
        """Arrange a [batch, window, features] tensor the way the chosen network expects."""
        return tensor.permute(0, 2, 1) if self.model_type == "cnn" else tensor

    def _predict_with(self, network, x: np.ndarray) -> np.ndarray:
        """Chunked forward pass in evaluation mode; returns predictions in cycles."""
        torch, _ = _import_torch()
        network.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(x), _PREDICT_CHUNK):
                chunk = torch.from_numpy(x[start:start + _PREDICT_CHUNK].astype(np.float32))
                outputs.append(network(self._forward_input(chunk)).reshape(-1).numpy())
        return np.concatenate(outputs).astype(float) * self.y_std_ + self.y_mean_

    # ------------------------------------------------------------ fit / predict
    def fit(self, X_seq, y, X_val_seq=None, y_val=None, *, n_epochs: int | None = None) -> "DeepRegressor":
        """Train the network.

        With validation windows (X_val_seq, y_val): train up to `epochs` epochs, track the validation RMSE
        after each one, stop after `patience` epochs without improvement, and restore the best epoch.
        The validation windows should be the validation CUT windows (RAW predictions are scored).
        Without validation windows: train exactly n_epochs (default: the configured epochs); this is how
        the final model reuses best_epochs found during selection. n_epochs is a maximum when validating.
        """
        torch, nn = _import_torch()
        x = self._check_sequences(X_seq, "X_seq")
        labels = np.asarray(y, dtype=float).ravel()
        if len(labels) != len(x) or not np.isfinite(labels).all():
            raise ValueError("y must be finite and have one value per window in X_seq.")
        if (X_val_seq is None) != (y_val is None):
            raise ValueError("Pass both X_val_seq and y_val, or neither.")
        has_val = X_val_seq is not None
        if has_val:
            x_val = self._check_sequences(X_val_seq, "X_val_seq")
            y_val_arr = np.asarray(y_val, dtype=float).ravel()
            if len(y_val_arr) != len(x_val) or x_val.shape[1:] != x.shape[1:]:
                raise ValueError("Validation windows must match X_seq in window size and features, one label each.")
        max_epochs = self.epochs if n_epochs is None else int(n_epochs)
        if max_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {n_epochs!r}")

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.window_size_, self.n_features_ = x.shape[1], x.shape[2]
        self.y_mean_ = float(labels.mean())
        self.y_std_ = float(labels.std()) or 1.0  # a constant label would otherwise divide by zero
        network = _build_network(self.model_type, self.n_features_, self.window_size_)
        optimizer = torch.optim.Adam(network.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        x_t = torch.from_numpy(x.astype(np.float32))
        y_t = torch.from_numpy(((labels - self.y_mean_) / self.y_std_).astype(np.float32)).reshape(-1, 1)

        best_rmse, best_state, best_index, bad_epochs = float("inf"), None, 0, 0
        self.history_ = []
        for epoch in range(max_epochs):
            network.train()
            order = rng.permutation(len(x))
            total_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = torch.from_numpy(order[start:start + self.batch_size])
                optimizer.zero_grad()
                loss = loss_fn(network(self._forward_input(x_t[batch])), y_t[batch])
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(batch)
            record = {"epoch": epoch, "train_loss": total_loss / len(order)}
            if has_val:
                val_pred = self._predict_with(network, x_val)
                record["val_rmse"] = float(np.sqrt(np.mean((val_pred - y_val_arr) ** 2)))
                if record["val_rmse"] < best_rmse:
                    best_rmse, best_index, bad_epochs = record["val_rmse"], epoch, 0
                    best_state = copy.deepcopy(network.state_dict())
                else:
                    bad_epochs += 1
            self.history_.append(record)
            if has_val and bad_epochs >= self.patience:
                break

        if has_val:
            network.load_state_dict(best_state)
            self.best_epoch_index = best_index
        else:
            self.best_epoch_index = len(self.history_) - 1  # trained a fixed number of epochs
        network.eval()
        self._network = network
        return self

    def predict(self, X_seq) -> np.ndarray:
        """Predict RUL in cycles (raw, not clipped) for windows of shape [n, window, features]."""
        if self._network is None:
            raise NotFittedError("DeepRegressor is not fitted yet: call fit() first.")
        x = self._check_sequences(X_seq, "X_seq")
        if x.shape[1:] != (self.window_size_, self.n_features_):
            raise ValueError(f"Expected windows of shape [n, {self.window_size_}, {self.n_features_}], got {x.shape}.")
        return self._predict_with(self._network, x)

    # ------------------------------------------------------------ saving (joblib-friendly)
    def __getstate__(self) -> dict:
        """Pickle the weights as plain numpy arrays (a state_dict), never the torch module itself."""
        state = self.__dict__.copy()
        network = state.pop("_network")
        state["_weights"] = None if network is None else {
            name: tensor.detach().cpu().numpy() for name, tensor in network.state_dict().items()}
        return state

    def __setstate__(self, state: dict) -> None:
        """Rebuild the network from the saved weights (needs PyTorch to be installed)."""
        weights = state.pop("_weights")
        self.__dict__.update(state)
        self._network = None
        if weights is not None:
            torch, _ = _import_torch()
            network = _build_network(self.model_type, self.n_features_, self.window_size_)
            network.load_state_dict({name: torch.from_numpy(array) for name, array in weights.items()})
            network.eval()
            self._network = network

    def save(self, path: str | Path) -> None:
        """Write the fitted model to a joblib file."""
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "DeepRegressor":
        """Read a model written by save()."""
        return joblib.load(path)


def main() -> None:
    """Install check: train a tiny model on random data for a few epochs and test a save/load round trip."""
    cfg = config.load_config()
    cfg["deep"]["enabled"] = True  # only for this check
    reason = deep_skip_reason(cfg)
    if reason:
        logger.warning("Deep model unavailable: %s", reason)
        return
    rng = np.random.default_rng(cfg["seed"])
    x = rng.normal(size=(300, 10, 4))
    y = 50.0 + 10.0 * x[:, -1, 0]
    model = DeepRegressor(cfg).fit(x[:200], y[:200], x[200:], y[200:], n_epochs=5)
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    same = np.allclose(joblib.load(buffer).predict(x[200:]), model.predict(x[200:]))
    logger.info("%s trained: best_epochs=%d, save/load round trip identical=%s", model.model_type, model.best_epochs, same)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
