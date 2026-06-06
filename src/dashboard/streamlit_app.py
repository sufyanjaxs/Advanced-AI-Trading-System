from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def run_streamlit() -> None:
    st.set_page_config(
        page_title="AI Trading System",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Advanced AI Trading System")
    st.markdown("Enterprise-grade algorithmic trading platform")
    _render_sidebar()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Portfolio Value", "$104,230", "+4.23%")
    with col2:
        st.metric("Daily P&L", "+$1,230", "+1.2%")
    with col3:
        st.metric("Sharpe Ratio", "1.85", "+0.15")
    with col4:
        st.metric("Open Positions", "3", "")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Portfolio",
            "Positions",
            "Performance",
            "AI Insights",
            "Risk Metrics",
        ]
    )
    with tab1:
        _render_portfolio_tab()
    with tab2:
        _render_positions_tab()
    with tab3:
        _render_performance_tab()
    with tab4:
        _render_ai_insights_tab()
    with tab5:
        _render_risk_tab()


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Controls")
        if st.button(
            "Start Trading", type="primary", use_container_width=True
        ):
            st.success("Trading started")
        if st.button(
            "Stop Trading", type="secondary", use_container_width=True
        ):
            st.warning("Trading stopped")
        st.divider()
        st.header("System Status")
        st.info("🟢 Running")
        st.text("Uptime: 72h")
        st.text("Active Models: 5/8")
        st.text("Data Providers: 2")
        st.divider()
        st.header("Market Regime")
        st.info("📊 Ranging")
        st.progress(0.45, text="Confidence: 45%")
        st.divider()
        st.header("Quick Stats")
        st.text("Trades Today: 12")
        st.text("Win Rate: 58.3%")
        st.text("Best Trade: +$450")
        st.text("Worst Trade: -$120")


def _render_portfolio_tab() -> None:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("Equity Curve")
        dates = pd.date_range(
            end=pd.Timestamp.now(), periods=30, freq="D"
        )
        values = [100000 * (1 + (i / 30 - 0.5) * 0.1) for i in range(30)]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=values,
                mode="lines",
                name="Portfolio Value",
                line=dict(color="#00ff88", width=2),
            )
        )
        fig.update_layout(
            height=400,
            template="plotly_dark",
            showlegend=True,
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Allocation")
        st.metric("Cash", "$48,500", "48.5%")
        st.metric("BTC", "$32,000", "32.0%")
        st.metric("ETH", "$12,500", "12.5%")
        st.metric("SOL", "$7,000", "7.0%")


def _render_positions_tab() -> None:
    positions = [
        {
            "Symbol": "BTC/USD",
            "Side": "Long",
            "Size": "0.5",
            "Entry": "$48,200",
            "Current": "$49,800",
            "P&L": "+$800",
            "Return": "+3.32%",
        },
        {
            "Symbol": "ETH/USD",
            "Side": "Long",
            "Size": "5.0",
            "Entry": "$3,100",
            "Current": "$3,250",
            "P&L": "+$750",
            "Return": "+4.84%",
        },
        {
            "Symbol": "SOL/USD",
            "Side": "Short",
            "Size": "50",
            "Entry": "$145",
            "Current": "$140",
            "P&L": "+$250",
            "Return": "+3.45%",
        },
    ]
    st.dataframe(
        positions,
        use_container_width=True,
        column_config={
            "P&L": st.column_config.TextColumn("P&L", width="small"),
        },
    )


def _render_performance_tab() -> None:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Sharpe Ratio", "1.85", "+0.15")
        st.metric("Sortino Ratio", "2.12", "+0.18")
        st.metric("Calmar Ratio", "3.45", "+0.25")
    with col2:
        st.metric("Max Drawdown", "-5.2%", "-0.3%")
        st.metric("Win Rate", "58.3%", "+2.1%")
        st.metric("Profit Factor", "2.15", "+0.12")
    with col3:
        st.metric("Avg Win", "+$320", "+$15")
        st.metric("Avg Loss", "-$145", "-$5")
        st.metric("Total Trades", "847", "+12")


def _render_ai_insights_tab() -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Predictions")
        models = {
            "XGBoost": 0.72,
            "LightGBM": 0.68,
            "LSTM": 0.75,
            "Transformer": 0.71,
            "Ensemble": 0.74,
        }
        for model, pred in models.items():
            st.text(f"{model}: {pred:.1%}")
            st.progress(pred)
    with col2:
        st.subheader("Feature Importance")
        features = {
            "RSI_14": 0.15,
            "MACD": 0.12,
            "Volume": 0.11,
            "Volatility": 0.10,
            "Sentiment": 0.08,
        }
        for feat, imp in sorted(
            features.items(), key=lambda x: x[1], reverse=True
        ):
            st.text(f"{feat}: {imp:.1%}")
            st.progress(imp)
    st.subheader("Trade Rationale")
    st.info(
        "Current recommendation: BUY BTC/USD | Confidence: 74% | "
        "Regime: Ranging | Risk/Reward: 1:2.5 | "
        "Key drivers: RSI oversold bounce, positive MACD crossover, "
        "institutional inflow detected"
    )


def _render_risk_tab() -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Value at Risk")
        st.metric("VaR (95%)", "-2.1%")
        st.metric("CVaR (95%)", "-3.4%")
        st.metric("Volatility (Ann.)", "18.5%")
    with col2:
        st.subheader("Risk Limits")
        st.text("Position Limit: 10%")
        st.progress(0.6)
        st.text("Leverage Limit: 2x")
        st.progress(0.35)
        st.text("Drawdown Limit: 20%")
        st.progress(0.26)
        st.text("Daily Loss Limit: 5%")
        st.progress(0.4)


if __name__ == "__main__":
    run_streamlit()
