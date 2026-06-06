# Quantitative Analysis

## Regime Detection

| Method | Algorithm | Output |
|--------|-----------|--------|
| HMM | Gaussian Hidden Markov Model | Bull/Bear/Ranging/High Vol |
| Variance Ratio | Lo-MacKinlay Test | Trending/Ranging/High Vol |
| Volatility | Rolling percentile | Low/Normal/High Volatility |
| ADX | Average Directional Index | Trend strength classification |

## Volatility Forecasting

| Model | Description |
|-------|-------------|
| GARCH(1,1) | Autoregressive conditional heteroskedasticity |
| EWMA | Exponentially weighted moving average |
| Parkinson | High-low price volatility |
| Yang-Zhang | Open-high-low-close volatility |

## Statistical Arbitrage

- Cointegration testing (Engle-Granger, ADF)
- Pairs trading with dynamic hedge ratios
- Half-life mean reversion calculation
- Hurst exponent for market efficiency

## Market Microstructure

- VPIN (Volume-synchronized Probability of Informed Trading)
- Order flow imbalance / Cumulative delta
- Amihud illiquidity ratio
- Bid-ask spread analysis
- Trade sign classification (tick rule / quote rule)
