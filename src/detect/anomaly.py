"""Anomaly detectors: Isolation Forest baselines and PyTorch Autoencoder."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class WindowIsolationForest:
    """Normal-only Isolation Forest trained on behavioral window features."""

    def __init__(self, contamination: float = 0.03, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=120,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(self, x_normal: np.ndarray) -> WindowIsolationForest:
        xs = self.scaler.fit_transform(x_normal)
        self.model.fit(xs)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """Return anomaly scores in [0, 1] (higher = more anomalous)."""
        xs = self.scaler.transform(x)
        raw = -self.model.decision_function(xs)
        # Sigmoid-like normalization around decision boundary 0
        return 1.0 / (1.0 + np.exp(-3.0 * raw))

    def predict(self, x: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x)
        return (self.model.predict(xs) == -1).astype(int)


class FlowIsolationForest:
    """Per-flow Isolation Forest baseline for window-vs-flow ablation."""

    def __init__(self, contamination: float = 0.03, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(self, x_normal_flows: np.ndarray) -> FlowIsolationForest:
        xs = self.scaler.fit_transform(x_normal_flows)
        self.model.fit(xs)
        return self

    def score_flows(self, x_flows: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x_flows)
        raw = -self.model.decision_function(xs)
        return 1.0 / (1.0 + np.exp(-3.0 * raw))

    def predict_flows(self, x_flows: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x_flows)
        return (self.model.predict(xs) == -1).astype(int)


class _AEReconstructionNet(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderAnomalyDetector:
    """PyTorch Autoencoder (input -> 32 -> 8 -> 32 -> input) trained on normal windows."""

    def __init__(self, input_dim: int, seed: int = 42) -> None:
        self.input_dim = input_dim
        self.seed = seed
        self.scaler = StandardScaler()
        torch.manual_seed(seed)
        self.net = _AEReconstructionNet(input_dim)
        self.threshold: float = 0.5
        self.scale_ref: float = 1.0

    def fit(
        self,
        x_normal_train: np.ndarray,
        x_normal_val: np.ndarray,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 1e-3,
        fpr_quantile: float = 0.97,
    ) -> AutoencoderAnomalyDetector:
        xs_train = self.scaler.fit_transform(x_normal_train).astype(np.float32)
        ds = TensorDataset(torch.from_numpy(xs_train))
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.net.train()
        for _ in range(epochs):
            for (batch,) in loader:
                opt.zero_grad()
                recon = self.net(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()

        val_mse = self.raw_mse(x_normal_val)
        self.threshold = float(np.quantile(val_mse, fpr_quantile))
        self.scale_ref = max(1e-6, self.threshold)
        return self

    def raw_mse(self, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        xs = self.scaler.transform(x).astype(np.float32)
        with torch.no_grad():
            t = torch.from_numpy(xs)
            recon = self.net(t)
            mse = torch.mean((recon - t) ** 2, dim=1).numpy()
        return mse

    def score(self, x: np.ndarray) -> np.ndarray:
        """Return normalized anomaly score in [0, 1]."""
        mse = self.raw_mse(x)
        ratio = mse / max(1e-6, self.scale_ref)
        return np.clip(ratio / (1.0 + ratio) * 1.5, 0.0, 1.0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.raw_mse(x) > self.threshold).astype(int)
