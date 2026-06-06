# Risk Management

Institutional-grade risk controls for capital preservation.

## Position Sizing

| Method | Description |
|--------|-------------|
| Kelly Criterion | Optimal position sizing based on win rate and odds |
| Fixed Fraction | Risk % of capital per trade |
| VaR-based | Position size limited by Value at Risk |
| Risk Parity | Equal risk contribution across assets |

## Controls

- **Circuit Breaker**: Halts trading on max daily loss, consecutive losses, or trade limits
- **Drawdown Controller**: Reduces exposure as drawdown increases
- **Volatility Exposure**: Adjusts position size based on market volatility
- **Dynamic Stop Loss**: ATR-based trailing stops
- **Dynamic Take Profit**: Risk/reward based targets
- **Emergency Shutdown**: Manual override with callback system
