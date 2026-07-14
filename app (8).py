import pandas as pd
import streamlit as st

from trading_bot import (
    resolve_ticker,
    fetch_data,
    add_indicators,
    train_model,
    generate_signals,
    backtest,
    performance_metrics,
)

st.set_page_config(page_title="Indian Market Virtual Trading Bot", layout="wide")

st.title("📈 Indian Stock/ETF Virtual Trading Bot (NSE & BSE)")

st.warning(
    "**This is a virtual (paper) trading simulator for learning purposes only.** "
    "It uses a simple machine-learning model on technical indicators. Directional "
    "accuracy on stock markets is typically only around 50-58%, even for well-built "
    "models — backtest results do **not** guarantee future performance. Nothing here "
    "is investment advice, and no real orders are ever placed.",
    icon="⚠️",
)

POPULAR = {
    "NSE Stocks": ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC", "TATAMOTORS"],
    "NSE ETFs": ["NIFTYBEES", "GOLDBEES", "BANKBEES", "JUNIORBEES"],
    "BSE Stocks": ["RELIANCE", "TCS", "INFY", "HDFCBANK"],
}

with st.sidebar:
    st.header("Setup")
    exchange = st.selectbox("Exchange", ["NSE", "BSE"])
    quick_pick = st.selectbox(
        "Quick pick (or type your own below)",
        ["-- custom --"] + POPULAR[f"{exchange} Stocks" if f"{exchange} Stocks" in POPULAR else "NSE Stocks"]
        + (POPULAR["NSE ETFs"] if exchange == "NSE" else []),
    )
    default_symbol = "" if quick_pick == "-- custom --" else quick_pick
    symbol = st.text_input("Ticker symbol (without exchange suffix)", value=default_symbol or "RELIANCE")

    period = st.selectbox("Historical period", ["6mo", "1y", "2y", "5y"], index=2)
    initial_capital = st.number_input(
        "Virtual starting capital (₹)", min_value=1000, value=100000, step=1000
    )
    deploy_pct = st.slider("% of cash to deploy per BUY signal", 10, 100, 100, step=10) / 100

    run_button = st.button("🚀 Run Virtual Backtest", type="primary", use_container_width=True)

if run_button:
    ticker = resolve_ticker(symbol, exchange)

    with st.spinner(f"Fetching data for {ticker}..."):
        try:
            raw_df = fetch_data(ticker, period=period)
        except Exception as e:
            st.error(f"Could not fetch data: {e}")
            st.stop()

    df = add_indicators(raw_df)

    if len(df) < 100:
        st.error("Not enough historical data after indicator calculation. Try a longer period.")
        st.stop()

    model, train_acc, test_acc, split_idx = train_model(df)
    df = generate_signals(df, model)

    bt_df, trades, final_cash, final_shares, final_value = backtest(
        df, initial_capital=initial_capital, deploy_pct=deploy_pct, start_idx=split_idx
    )
    metrics = performance_metrics(bt_df, trades, initial_capital, final_value)

    st.subheader(f"Results for {ticker}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model test accuracy", f"{test_acc*100:.1f}%", help="Accuracy predicting next-day direction on unseen (held-out) data.")
    c2.metric("Strategy return", f"{metrics['total_return_pct']:.2f}%")
    c3.metric("Buy & hold return", f"{metrics['buy_hold_return_pct']:.2f}%")
    c4.metric("Max drawdown", f"{metrics['max_drawdown_pct']:.2f}%")

    c5, c6, c7 = st.columns(3)
    c5.metric("Sharpe ratio (annualized)", f"{metrics['sharpe_ratio']:.2f}")
    c6.metric("Number of trades", metrics["num_trades"])
    c7.metric("Win rate (closed trades)", f"{metrics['win_rate_pct']:.1f}%")

    if test_acc < 0.55:
        st.info(
            f"Test accuracy ({test_acc*100:.1f}%) is close to a coin flip. This model is "
            "not finding a strong, reliable edge on this stock/period — which is normal "
            "and expected for short-term price direction."
        )

    st.markdown("#### Price & Portfolio Value")
    tab1, tab2 = st.tabs(["Portfolio equity curve", "Price with buy/sell markers"])

    with tab1:
        st.line_chart(bt_df["Portfolio_Value"])

    with tab2:
        price_chart_df = bt_df[["Close"]].copy()
        st.line_chart(price_chart_df)
        if trades:
            trades_df = pd.DataFrame(trades)
            st.caption("Trade markers are listed in the table below (charting overlays kept simple in this MVP).")

    st.markdown("#### Trade Log (virtual only)")
    if trades:
        trades_df = pd.DataFrame(trades)
        trades_df["date"] = pd.to_datetime(trades_df["date"]).dt.date
        st.dataframe(trades_df, use_container_width=True)
    else:
        st.write("No trades were triggered in this period.")

    st.markdown("#### Final Virtual Portfolio")
    st.write(
        f"Cash: ₹{final_cash:,.2f} | Shares held: {final_shares} | "
        f"**Total value: ₹{final_value:,.2f}**"
    )

    with st.expander("See indicator data (last 20 rows)"):
        st.dataframe(df.tail(20))

else:
    st.info("Set your parameters in the sidebar and click **Run Virtual Backtest** to get started.")

st.divider()
st.caption(
    "Data source: Yahoo Finance via yfinance. NSE tickers use a `.NS` suffix, BSE tickers use `.BO`. "
    "This tool is for education/paper-trading only and is not financial advice."
)
