from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import ModelType
from src.ml_engine.base import BaseModel

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1), :]


class _LSTMModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_dim: int = 1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out[:, -1, :])
        lstm_out = self.dropout(lstm_out)
        return self.fc(lstm_out)


class _GRUModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_dim: int = 1,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x)
        gru_out = self.layer_norm(gru_out[:, -1, :])
        gru_out = self.dropout(gru_out)
        return self.fc(gru_out)


class _TransformerModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.layer_norm(x[:, -1, :])
        x = self.dropout(x)
        return self.fc(x)


class _TemporalFusionTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.lstm_encoder = nn.LSTM(
            d_model, d_model, batch_first=True, bidirectional=True
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model * 2,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        lstm_out, _ = self.lstm_encoder(x)
        transformer_out = self.transformer(lstm_out)
        out = self.fc(transformer_out[:, -1, :])
        return out


class _CNNLSTMHybrid(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int = 60,
        cnn_channels: int = 64,
        kernel_size: int = 3,
        lstm_hidden: int = 64,
        dropout: float = 0.2,
        output_dim: int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            input_dim, cnn_channels, kernel_size, padding=kernel_size // 2
        )
        self.conv2 = nn.Conv1d(
            cnn_channels, cnn_channels, kernel_size, padding=kernel_size // 2
        )
        self.pool = nn.AdaptiveAvgPool1d(seq_len)
        self.lstm = nn.LSTM(
            cnn_channels,
            lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        lstm_out = self.dropout(lstm_out)
        return self.fc(lstm_out)


class _DeepLearningBase(BaseModel):
    def __init__(
        self,
        model_type: ModelType,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required. Install with: pip install torch"
            )
        super().__init__(model_type, hyperparameters)
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self._model_core: Optional[nn.Module] = None
        self._seq_length = self.hyperparameters.get("seq_length", 60)
        self._batch_size = self.hyperparameters.get("batch_size", 64)
        self._epochs = self.hyperparameters.get("epochs", 100)
        self._lr = self.hyperparameters.get("learning_rate", 0.001)
        self._early_stop_patience = self.hyperparameters.get(
            "early_stop_patience", 10
        )

    def _prepare_sequences(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        values = X.values.astype(np.float32)
        targets = y.values.astype(np.float32)
        sequences, labels = [], []
        for i in range(len(values) - self._seq_length):
            sequences.append(values[i : i + self._seq_length])
            labels.append(targets[i + self._seq_length])
        return (
            torch.tensor(np.array(sequences), dtype=torch.float32),
            torch.tensor(np.array(labels), dtype=torch.float32),
        )

    def _train_loop(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        optimizer = optim.AdamW(
            self._model_core.parameters(), lr=self._lr
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.MSELoss()
        best_val_loss = float("inf")
        patience_counter = 0
        self._model_core.train()
        for epoch in range(self._epochs):
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = (
                    batch_X.to(self.device),
                    batch_y.to(self.device),
                )
                optimizer.zero_grad()
                outputs = self._model_core(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self._model_core.parameters(), 1.0
                )
                optimizer.step()
                train_loss += loss.item()
            avg_train_loss = train_loss / len(train_loader)
            if val_loader is not None:
                val_loss = self._validate(val_loader, criterion)
                scheduler.step(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= self._early_stop_patience:
                    break

    def _validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module,
    ) -> float:
        self._model_core.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = (
                    batch_X.to(self.device),
                    batch_y.to(self.device),
                )
                outputs = self._model_core(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                total_loss += loss.item()
        self._model_core.train()
        return total_loss / len(val_loader)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> _DeepLearningBase:
        X_seq, y_seq = self._prepare_sequences(X, y)
        dataset = TensorDataset(X_seq, y_seq)
        split_idx = int(len(dataset) * 0.8)
        train_dataset, val_dataset = (
            dataset[:split_idx],
            dataset[split_idx:],
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self._batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self._batch_size,
            shuffle=False,
        )
        self._model_core = self._build_model()
        self._model_core.to(self.device)
        self._train_loop(train_loader, val_loader)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted or self._model_core is None:
            raise RuntimeError("Model must be fitted before prediction")
        self._model_core.eval()
        values = X.values.astype(np.float32)
        sequences = []
        for i in range(len(values) - self._seq_length):
            sequences.append(values[i : i + self._seq_length])
        if not sequences:
            return np.array([])
        X_tensor = torch.tensor(np.array(sequences), dtype=torch.float32).to(
            self.device
        )
        with torch.no_grad():
            predictions = self._model_core(X_tensor).cpu().numpy().flatten()
        return predictions


class LSTMModel(_DeepLearningBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.LSTM, hyperparameters)

    def _build_model(self) -> nn.Module:
        return _LSTMModel(
            input_dim=self.hyperparameters.get("input_dim", 10),
            hidden_dim=self.hyperparameters.get("hidden_dim", 128),
            num_layers=self.hyperparameters.get("num_layers", 2),
            dropout=self.hyperparameters.get("dropout", 0.2),
        )


class GRUModel(_DeepLearningBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.GRU, hyperparameters)

    def _build_model(self) -> nn.Module:
        return _GRUModel(
            input_dim=self.hyperparameters.get("input_dim", 10),
            hidden_dim=self.hyperparameters.get("hidden_dim", 128),
            num_layers=self.hyperparameters.get("num_layers", 2),
            dropout=self.hyperparameters.get("dropout", 0.2),
        )


class TransformerModel(_DeepLearningBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.TRANSFORMER, hyperparameters)

    def _build_model(self) -> nn.Module:
        return _TransformerModel(
            input_dim=self.hyperparameters.get("input_dim", 10),
            d_model=self.hyperparameters.get("d_model", 128),
            nhead=self.hyperparameters.get("nhead", 8),
            num_layers=self.hyperparameters.get("num_layers", 4),
            dropout=self.hyperparameters.get("dropout", 0.1),
        )


class TemporalFusionTransformer(_DeepLearningBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            ModelType.TEMPORAL_FUSION_TRANSFORMER, hyperparameters
        )

    def _build_model(self) -> nn.Module:
        return _TemporalFusionTransformer(
            input_dim=self.hyperparameters.get("input_dim", 10),
            d_model=self.hyperparameters.get("d_model", 128),
            nhead=self.hyperparameters.get("nhead", 8),
            num_layers=self.hyperparameters.get("num_layers", 3),
            dropout=self.hyperparameters.get("dropout", 0.1),
        )


class CNNLSTMHybrid(_DeepLearningBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.CNN_LSTM, hyperparameters)

    def _build_model(self) -> nn.Module:
        return _CNNLSTMHybrid(
            input_dim=self.hyperparameters.get("input_dim", 10),
            seq_len=self.hyperparameters.get("seq_length", 60),
            cnn_channels=self.hyperparameters.get("cnn_channels", 64),
            kernel_size=self.hyperparameters.get("kernel_size", 3),
            lstm_hidden=self.hyperparameters.get("lstm_hidden", 64),
            dropout=self.hyperparameters.get("dropout", 0.2),
        )
