from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin


class VPINCalculator:
    def __init__(self, n_buckets: int = 50, sample_size: int = 10000):
        self.n_buckets = n_buckets
        self.sample_size = sample_size

    def calculate(self, trades: pd.DataFrame) -> pd.Series:
        if "price" not in trades.columns or "volume" not in trades.columns:
            raise ValueError("Trades must have 'price' and 'volume' columns")
        if "side" not in trades.columns:
            trades = trades.copy()
            trades["side"] = self._classify_trade_sign(
                trades["price"].values
            )
        bucket_volume = trades["volume"].sum() / self.n_buckets
        vpin_values = []
        current_bucket = {"buy": 0.0, "sell": 0.0, "volume": 0.0}
        bucket_idx = 0
        for _, trade in trades.iterrows():
            side = "buy" if trade["side"] == 1 else "sell"
            remaining = trade["volume"]
            while remaining > 0:
                space = bucket_volume - current_bucket["volume"]
                if space <= 0:
                    vpin = abs(
                        current_bucket["buy"] - current_bucket["sell"]
                    ) / bucket_volume
                    vpin_values.append(vpin)
                    current_bucket = {"buy": 0.0, "sell": 0.0, "volume": 0.0}
                    bucket_idx += 1
                    continue
                allocation = min(remaining, space)
                current_bucket[side] += allocation
                current_bucket["volume"] += allocation
                remaining -= allocation
        return pd.Series(
            vpin_values, name="vpin", dtype=float
        )

    @staticmethod
    def _classify_trade_sign(prices: np.ndarray) -> np.ndarray:
        side = np.zeros(len(prices))
        price_diffs = np.diff(prices, prepend=prices[0])
        side[price_diffs > 0] = 1
        side[price_diffs < 0] = -1
        for i in range(1, len(side)):
            if side[i] == 0:
                side[i] = side[i - 1]
        return side


class TradeSignClassifier:
    @staticmethod
    def classify(
        trades: pd.DataFrame,
        quote: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        if "price" not in trades.columns:
            raise ValueError("Trades must have 'price' column")
        if quote is not None:
            return TradeSignClassifier._quote_rule(trades, quote)
        return TradeSignClassifier._tick_rule(trades)

    @staticmethod
    def _tick_rule(trades: pd.DataFrame) -> pd.Series:
        prices = trades["price"].values
        side = np.zeros(len(prices))
        price_diffs = np.diff(prices, prepend=prices[0])
        side[price_diffs > 0] = 1
        side[price_diffs < 0] = -1
        for i in range(1, len(side)):
            if side[i] == 0:
                side[i] = side[i - 1]
        return pd.Series(side, index=trades.index, name="side")

    @staticmethod
    def _quote_rule(
        trades: pd.DataFrame, quote: pd.DataFrame
    ) -> pd.Series:
        side = pd.Series(0, index=trades.index, name="side")
        for idx in trades.index:
            if idx in quote.index:
                trade_price = trades.loc[idx, "price"]
                bid = quote.loc[idx, "bid"]
                ask = quote.loc[idx, "ask"]
                if trade_price > (bid + ask) / 2:
                    side[idx] = 1
                elif trade_price < (bid + ask) / 2:
                    side[idx] = -1
                else:
                    side[idx] = 0
        return side


class OrderFlowAnalyzer(LoggerMixin):
    @staticmethod
    def calculate_delta(
        trades: pd.DataFrame, freq: str = "1min"
    ) -> pd.Series:
        if "side" not in trades.columns or "volume" not in trades.columns:
            raise ValueError(
                "Trades must have 'side' and 'volume' columns"
            )
        delta = trades["side"] * trades["volume"]
        return delta.resample(freq).sum()

    @staticmethod
    def calculate_cumulative_delta(
        trades: pd.DataFrame,
    ) -> pd.Series:
        delta = OrderFlowAnalyzer.calculate_delta(
            trades, freq="1s"
        )
        return delta.cumsum()

    @staticmethod
    def calculate_delta_divergence(
        trades: pd.DataFrame, price: pd.Series, window: int = 20
    ) -> pd.Series:
        delta = OrderFlowAnalyzer.calculate_delta(trades, "1min")
        price_returns = price.resample("1min").last().pct_change()
        delta_z = (
            delta - delta.rolling(window).mean()
        ) / delta.rolling(window).std().replace(0, float("inf"))
        price_z = (
            price_returns - price_returns.rolling(window).mean()
        ) / price_returns.rolling(window).std().replace(0, float("inf"))
        divergence = delta_z - price_z
        return divergence


class LiquidityAnalyzer(LoggerMixin):
    @staticmethod
    def amihud_illiquidity(
        returns: pd.Series, volume: pd.Series, window: int = 20
    ) -> pd.Series:
        illiq = abs(returns) / volume.replace(0, float("inf"))
        return illiq.rolling(window).mean()

    @staticmethod
    def quoted_spread(
        bid: pd.Series, ask: pd.Series, mid: pd.Series
    ) -> pd.Series:
        return (ask - bid) / mid.replace(0, float("inf"))

    @staticmethod
    def effective_spread(
        trade_price: pd.Series,
        mid_price: pd.Series,
    ) -> pd.Series:
        return (
            2 * abs(trade_price - mid_price) / mid_price.replace(0, float("inf"))
        )

    @staticmethod
    def market_depth(
        bids: pd.DataFrame,
        asks: pd.DataFrame,
        depth_levels: int = 10,
    ) -> pd.Series:
        bid_depth = bids.iloc[:, :depth_levels].sum(axis=1)
        ask_depth = asks.iloc[:, :depth_levels].sum(axis=1)
        return (bid_depth + ask_depth) / 2


class MicrostructureAnalyzer(LoggerMixin):
    def __init__(self):
        self.vpin_calculator = VPINCalculator()
        self.trade_classifier = TradeSignClassifier()
        self.order_flow = OrderFlowAnalyzer()
        self.liquidity = LiquidityAnalyzer()

    def analyze(
        self,
        trades: pd.DataFrame,
        quotes: Optional[pd.DataFrame] = None,
        depth: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, pd.Series]:
        results: Dict[str, pd.Series] = {}
        if "side" not in trades.columns:
            trades = trades.copy()
            trades["side"] = self.trade_classifier.classify(
                trades, quotes
            )
        results["vpin"] = self.vpin_calculator.calculate(trades)
        results["delta"] = self.order_flow.calculate_delta(trades)
        results["cumulative_delta"] = (
            self.order_flow.calculate_cumulative_delta(trades)
        )
        if "volume" in trades.columns and "price" in trades.columns:
            price_series = trades["price"].resample("1min").last()
            volume_series = trades["volume"].resample("1min").sum()
            returns = price_series.pct_change()
            results["amihud_illiq"] = (
                self.liquidity.amihud_illiquidity(returns, volume_series)
            )
        if quotes is not None:
            results["quoted_spread"] = self.liquidity.quoted_spread(
                quotes["bid"], quotes["ask"], (quotes["bid"] + quotes["ask"]) / 2
            )
        if depth is not None:
            results["market_depth"] = self.liquidity.market_depth(
                depth.get("bids", pd.DataFrame()),
                depth.get("asks", pd.DataFrame()),
            )
        return results

    def get_toxicity_metrics(
        self, trades: pd.DataFrame, window: int = 50
    ) -> Dict[str, float]:
        if "side" not in trades.columns:
            raise ValueError("Trades must have 'side' column")
        buy_volume = trades[trades["side"] == 1]["volume"].sum()
        sell_volume = trades[trades["side"] == -1]["volume"].sum()
        total_volume = buy_volume + sell_volume
        vpin_series = self.vpin_calculator.calculate(trades)
        return {
            "buy_ratio": buy_volume / total_volume if total_volume > 0 else 0.5,
            "sell_ratio": sell_volume / total_volume if total_volume > 0 else 0.5,
            "avg_vpin": float(vpin_series.mean()),
            "vpin_std": float(vpin_series.std()),
            "vpin_z_score": float(
                (vpin_series.iloc[-1] - vpin_series.mean())
                / vpin_series.std()
                if len(vpin_series) > 1
                else 0
            ),
        }
