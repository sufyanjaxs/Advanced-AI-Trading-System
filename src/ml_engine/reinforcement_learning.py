from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import ModelType
from src.ml_engine.base import BaseModel

try:
    import gymnasium as gym
    from gymnasium import spaces

    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False


class TradingEnvironment(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        prices: pd.DataFrame,
        features: pd.DataFrame,
        initial_balance: float = 10000.0,
        max_position: int = 1,
        transaction_cost: float = 0.001,
        window_size: int = 60,
        reward_scaling: float = 1.0,
        render_mode: Optional[str] = None,
    ):
        if not GYM_AVAILABLE:
            raise ImportError(
                "gymnasium is required. Install with: pip install gymnasium"
            )
        super().__init__()
        self.prices = prices
        self.features = features
        self.initial_balance = initial_balance
        self.max_position = max_position
        self.transaction_cost = transaction_cost
        self.window_size = window_size
        self.reward_scaling = reward_scaling
        self.render_mode = render_mode
        self.n_features = features.shape[1]
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size, self.n_features + 1),
            dtype=np.float32,
        )
        self._reset_state()

    def _reset_state(self) -> None:
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.total_reward = 0.0
        self._portfolio_values: List[float] = [self.initial_balance]

    def _get_observation(self) -> np.ndarray:
        start = self.current_step - self.window_size
        end = self.current_step
        price_window = self.prices.iloc[start:end].values.reshape(-1, 1)
        feature_window = self.features.iloc[start:end].values
        position_column = np.full(
            (self.window_size, 1), self.position / self.max_position
        )
        return np.concatenate(
            [price_window, feature_window, position_column], axis=1
        ).astype(np.float32)

    def _calculate_reward(self, new_price: float) -> float:
        if self.position == 0:
            return 0.0
        pnl = self.position * (new_price - self.entry_price)
        cost = abs(self.position) * new_price * self.transaction_cost
        raw_reward = (pnl - cost) / self.entry_price
        return raw_reward * self.reward_scaling

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self._reset_state()
        return self._get_observation(), {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        action -= 1
        current_price = self.prices.iloc[self.current_step]
        new_position = np.clip(
            self.position + action,
            -self.max_position,
            self.max_position,
        )
        reward = self._calculate_reward(current_price)
        if new_position != self.position:
            trade_value = abs(new_position - self.position) * current_price
            cost = trade_value * self.transaction_cost
            reward -= cost / self.initial_balance
            self.total_trades += 1
            if self.position != 0:
                trade_pnl = self.position * (
                    current_price - self.entry_price
                )
                if trade_pnl > 0:
                    self.winning_trades += 1
            if new_position != 0:
                self.entry_price = current_price
            self.position = new_position
        portfolio_value = self.balance + self.position * current_price
        self._portfolio_values.append(portfolio_value)
        self.total_reward += reward
        self.current_step += 1
        terminated = self.current_step >= len(self.prices) - 1
        truncated = portfolio_value <= 0
        return (
            self._get_observation(),
            float(reward),
            terminated,
            truncated,
            {"portfolio_value": portfolio_value, "position": self.position},
        )

    def get_performance_metrics(self) -> Dict[str, float]:
        pv = np.array(self._portfolio_values)
        returns = np.diff(pv) / pv[:-1]
        total_return = (pv[-1] - self.initial_balance) / self.initial_balance
        sharpe = (
            np.mean(returns) / np.std(returns) * np.sqrt(252)
            if np.std(returns) > 0
            else 0.0
        )
        max_dd = 0.0
        peak = pv[0]
        for v in pv:
            if v > peak:
                peak = v
            dd = (peak - v) / peak
            max_dd = max(max_dd, dd)
        win_rate = (
            self.winning_trades / self.total_trades if self.total_trades > 0 else 0.0
        )
        return {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
            "total_trades": self.total_trades,
            "win_rate": float(win_rate),
            "total_reward": float(self.total_reward),
            "final_portfolio_value": float(pv[-1]),
        }


class _RLBase(BaseModel):
    def __init__(
        self,
        model_type: ModelType,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ):
        if not GYM_AVAILABLE:
            raise ImportError(
                "gymnasium is required. Install with: pip install gymnasium"
            )
        super().__init__(model_type, hyperparameters)
        self._agent: Any = None
        try:
            from stable_baselines3 import PPO, SAC, DQN
            self._sb3_available = True
        except ImportError:
            self._sb3_available = False

    def _build_model(self) -> Any:
        raise NotImplementedError

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> _RLBase:
        if not self._sb3_available:
            raise ImportError(
                "stable-baselines3 is required. Install with: pip install stable-baselines3"
            )
        self._env = TradingEnvironment(
            prices=X["close"] if "close" in X.columns else X.iloc[:, 0],
            features=X,
            initial_balance=self.hyperparameters.get(
                "initial_balance", 10000
            ),
            window_size=self.hyperparameters.get("window_size", 60),
            transaction_cost=self.hyperparameters.get(
                "transaction_cost", 0.001
            ),
        )
        total_timesteps = self.hyperparameters.get(
            "total_timesteps", 50000
        )
        self._agent = self._build_model()
        self._agent.learn(total_timesteps=total_timesteps)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted or self._agent is None:
            raise RuntimeError("Model must be fitted before prediction")
        predictions = []
        env = TradingEnvironment(
            prices=X["close"] if "close" in X.columns else X.iloc[:, 0],
            features=X,
            window_size=self.hyperparameters.get("window_size", 60),
        )
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = self._agent.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            predictions.append(action - 1)
            done = terminated or truncated
        return np.array(predictions)


class PPOAgent(_RLBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.PPO, hyperparameters)

    def _build_model(self) -> Any:
        from stable_baselines3 import PPO
        from stable_baselines3.ppo import MlpPolicy

        return PPO(
            MlpPolicy,
            self._env,
            learning_rate=self.hyperparameters.get("learning_rate", 3e-4),
            n_steps=self.hyperparameters.get("n_steps", 2048),
            batch_size=self.hyperparameters.get("batch_size", 64),
            n_epochs=self.hyperparameters.get("n_epochs", 10),
            gamma=self.hyperparameters.get("gamma", 0.99),
            gae_lambda=self.hyperparameters.get("gae_lambda", 0.95),
            clip_range=self.hyperparameters.get("clip_range", 0.2),
            verbose=0,
        )


class SACAgent(_RLBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.SAC, hyperparameters)

    def _build_model(self) -> Any:
        from stable_baselines3 import SAC
        from stable_baselines3.sac import MlpPolicy

        return SAC(
            MlpPolicy,
            self._env,
            learning_rate=self.hyperparameters.get("learning_rate", 3e-4),
            buffer_size=self.hyperparameters.get("buffer_size", 1000000),
            batch_size=self.hyperparameters.get("batch_size", 256),
            tau=self.hyperparameters.get("tau", 0.005),
            gamma=self.hyperparameters.get("gamma", 0.99),
            verbose=0,
        )


class DQNAgent(_RLBase):
    def __init__(
        self, hyperparameters: Optional[Dict[str, Any]] = None
    ):
        super().__init__(ModelType.DQN, hyperparameters)

    def _build_model(self) -> Any:
        from stable_baselines3 import DQN
        from stable_baselines3.dqn import MlpPolicy

        return DQN(
            MlpPolicy,
            self._env,
            learning_rate=self.hyperparameters.get("learning_rate", 1e-3),
            buffer_size=self.hyperparameters.get("buffer_size", 100000),
            batch_size=self.hyperparameters.get("batch_size", 32),
            tau=self.hyperparameters.get("tau", 1.0),
            gamma=self.hyperparameters.get("gamma", 0.99),
            verbose=0,
        )


from typing import Sequence  # noqa: E402
