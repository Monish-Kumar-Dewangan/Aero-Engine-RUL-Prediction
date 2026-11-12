"""Leak-free preprocessing: operating-condition clusters and per-cluster sensor z-scores.

Design choice: the model features are ONLY the selected, normalised sensors.
unit_id, cycle and rul are never features: cycle would hand the model the engine's
age directly. The three operating settings are used only to assign a cluster.

Everything is learned in fit() from the training engines you pass in, and transform()
only applies those stored numbers. It is strictly row-wise: each output row depends on
that input row and the fitted statistics, never on other rows or later cycles.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler

from src import config, data_loader

logger = logging.getLogger(__name__)

EPSILON = 1e-8  # a per-cluster std at or below this counts as "never varies"


class Preprocessor:
    """Assign operating-condition clusters, z-score sensors per cluster, drop constant sensors.

    Fitted attributes (all None until fit() is called):
        settings_scaler_  StandardScaler fitted on the 3 operating settings.
        kmeans_           KMeans on the scaled settings (None when n_clusters == 1).
        cluster_stats_    {"mean": DataFrame, "std": DataFrame}; one row per cluster id,
                          one column per sensor (all 21, before any are dropped).
        selected_sensors_ Sensors kept, in file order. These are the model feature columns.
    """

    def __init__(self, n_clusters: int, std_threshold: float, seed: int) -> None:
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters!r}")
        if std_threshold < 0:
            raise ValueError(f"std_threshold must be >= 0, got {std_threshold!r}")
        self.n_clusters = n_clusters
        self.std_threshold = std_threshold
        self.seed = seed
        self.settings_scaler_: StandardScaler | None = None
        self.kmeans_: KMeans | None = None
        self.cluster_stats_: dict[str, pd.DataFrame] | None = None
        self.selected_sensors_: list[str] | None = None

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
        """Raise a clear ValueError if df lacks any of the given columns."""
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame is missing required column(s): {', '.join(missing)}")

    @staticmethod
    def _assign_clusters(kmeans: KMeans | None, scaled_settings: np.ndarray) -> np.ndarray:
        """Cluster id (0..n_clusters-1) for each row. One shared path for fit and transform."""
        if kmeans is None:
            return np.zeros(len(scaled_settings), dtype=int)
        return kmeans.predict(scaled_settings)

    # ------------------------------------------------------------ fit
    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        """Learn the scaler, clusters, per-cluster sensor statistics and kept sensors."""
        self._require_columns(train_df, data_loader.SETTING_COLS + data_loader.SENSOR_COLS)
        if len(train_df) < self.n_clusters:
            raise ValueError(f"Need at least n_clusters={self.n_clusters} rows to fit, got {len(train_df)}.")

        # (1) scale the operating settings, (2) cluster the scaled settings.
        settings = train_df[data_loader.SETTING_COLS].to_numpy(dtype=float)
        scaler = StandardScaler().fit(settings)
        scaled = scaler.transform(settings)
        kmeans = None
        if self.n_clusters > 1:
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(scaled)
        labels = self._assign_clusters(kmeans, scaled)

        # (3) per-cluster mean and std of every sensor (std with ddof=0, like StandardScaler).
        grouped = train_df[data_loader.SENSOR_COLS].astype(float).groupby(labels)
        mean, std = grouped.mean().sort_index(), grouped.std(ddof=0).sort_index()
        empty = sorted(set(range(self.n_clusters)) - set(mean.index))
        if empty:
            raise ValueError(f"Cluster(s) {empty} received no training rows; use fewer condition clusters.")

        # (4) drop a sensor when even its MOST variable cluster is (almost) constant.
        # Within-cluster std is essential: on FD002/FD004 the operating condition moves every
        # sensor, so a global std would never flag a sensor as constant.
        keep = std.max(axis=0) >= self.std_threshold
        selected = [c for c in data_loader.SENSOR_COLS if keep[c]]
        if not selected:
            raise ValueError("Every sensor was dropped as constant; check the data and std_threshold.")

        # Assign only after every step succeeded, so a failed refit cannot leave a mixed state.
        self.settings_scaler_, self.kmeans_ = scaler, kmeans
        self.cluster_stats_ = {"mean": mean, "std": std}
        self.selected_sensors_ = selected
        dropped = [c for c in data_loader.SENSOR_COLS if c not in selected]
        logger.info("Preprocessor fitted on %d rows, %d cluster(s); kept %d sensors, dropped %s",
                    len(train_df), self.n_clusters, len(selected), dropped or "none")
        return self

    def predict_clusters(self, df: pd.DataFrame) -> np.ndarray:
        """Assign operating-condition cluster IDs (0..n_clusters-1) without modifying df or refitting."""
        if self.settings_scaler_ is None:
            raise NotFittedError("Preprocessor is not fitted yet: call fit(train_df) before predict_clusters().")
        self._require_columns(df, data_loader.SETTING_COLS)
        if len(df) == 0:
            raise ValueError("Cannot predict clusters for an empty DataFrame.")
        scaled = self.settings_scaler_.transform(df[data_loader.SETTING_COLS].to_numpy(dtype=float))
        return self._assign_clusters(self.kmeans_, scaled)

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return unit_id, cycle, rul (if present) and the selected sensors z-scored per cluster.

        Does not mutate df and never refits anything. The operating settings are not returned.
        """
        if self.selected_sensors_ is None:
            raise NotFittedError("Preprocessor is not fitted yet: call fit(train_df) before transform().")
        selected = self.selected_sensors_
        self._require_columns(df, ["unit_id", "cycle"] + data_loader.SETTING_COLS + selected)
        if len(df) == 0:
            raise ValueError("Cannot transform an empty DataFrame.")
        if df[data_loader.SETTING_COLS + selected].isna().any().any():
            raise ValueError("Settings or sensor columns contain missing values.")

        scaled = self.settings_scaler_.transform(df[data_loader.SETTING_COLS].to_numpy(dtype=float))
        labels = self._assign_clusters(self.kmeans_, scaled)
        mean = self.cluster_stats_["mean"][selected].to_numpy()[labels]  # each row gets ITS cluster's mean
        std = self.cluster_stats_["std"][selected].to_numpy()[labels]
        # A cluster where this sensor never varied would divide by ~0: use 1.0 so values stay finite.
        divisor = np.where(std > EPSILON, std, 1.0)
        z = (df[selected].to_numpy(dtype=float) - mean) / divisor

        keep_cols = ["unit_id", "cycle"] + (["rul"] if "rul" in df.columns else [])
        return pd.concat([df[keep_cols].copy(), pd.DataFrame(z, columns=selected, index=df.index)], axis=1)


def main() -> None:
    """Fit on the training data of the configured subset and show which sensors are kept."""
    cfg = config.load_config()
    subset = cfg["subset"]
    try:
        train = data_loader.load_train(subset)
    except FileNotFoundError as error:  # a clear message and a non-zero exit code, not a traceback
        raise SystemExit(str(error)) from error
    pre = Preprocessor(cfg["condition_clusters"][subset], cfg["constant_std_threshold"], cfg["seed"]).fit(train)
    dropped = [c for c in data_loader.SENSOR_COLS if c not in pre.selected_sensors_]
    logger.info("%s: kept %d sensors %s", subset, len(pre.selected_sensors_), pre.selected_sensors_)
    logger.info("%s: dropped %d sensors %s", subset, len(dropped), dropped)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
