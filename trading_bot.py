"""
Virtual (paper) trading bot logic for Indian stocks/ETFs (NSE & BSE).

IMPORTANT: This is an educational/virtual-trading simulator only.
It does not place real orders and its predictions carry no guarantee
of future accuracy. See README.md for details.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier


FEATURES = [
    "SMA_10", "SMA_50", "EMA_10", "RSI", "MACD", "MACD_signal",
    "BB_upper", "BB_lower", "Volume_change", "Return",
]


def resolve_ticker(symbol: str, exchange: str) -> str:
    """Append the correct Yahoo Finance suffix for NSE / BSE tickers."""
    symbol = symbol.strip().upper()
    if exchange == "NSE" and not symbol.endswith(".NS"):
        return f"{symbol}.NS"
    if exchange == "BSE" and not symbol.endswith(".BO"):
        return f"{symbol}.BO"
    return symbol


def fetch_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Check the symbol and exchange."
        )
    # yfinance sometimes returns MultiIndex columns for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["BB_mid"] = df["Close"].rolling(20).mean()
    df["BB_std"] = df["Close"].rolling(20).std()
    df["BB_upper"] = df["BB_mid"] + 2 * df["BB_std"]
    df["BB_lower"] = df["BB_mid"] - 2 * df["BB_std"]

    df["Volume_change"] = df["Volume"].pct_change()
    df["Return"] = df["Close"].pct_change()

    # Target: did price go up the next day? (used only for training/backtest)
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    df = df.dropna()
    return df


def train_model(df: pd.DataFrame, test_size: float = 0.2):
    """Train a RandomForest classifier on a chronological train/test split.

    Returns the model plus honest train/test accuracy so the UI can show
    the person exactly how (un)reliable the signal is, rather than only
    reporting backtest returns.
    """
    X = df[FEATURES]
    y = df["Target"]

    split = int(len(df) * (1 - test_size))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42
    )
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    return model, train_acc, test_acc, split


def generate_signals(df: pd.DataFrame, model) -> pd.DataFrame:
    df = df.copy()
    df["Signal"] = model.predict(df[FEATURES])
    df["Signal_Proba_Up"] = model.predict_proba(df[FEATURES])[:, 1]
    return df


def backtest(
    df: pd.DataFrame,
    initial_capital: float = 100000.0,
    deploy_pct: float = 1.0,
    start_idx: int = 0,
):
    """Simulate virtual trading using the model's signals.

    Buys when signal == 1 (predicted up) and not already fully invested,
    sells when signal == 0 (predicted down) and holding shares.
    Pure long/flat strategy -- no shorting, no leverage.
    """
    df = df.iloc[start_idx:].copy()

    cash = initial_capital
    shares = 0
    portfolio_values = []
    trades = []

    for date, row in df.iterrows():
        price = float(row["Close"])
        signal = int(row["Signal"])

        if signal == 1 and cash > price:
            spend = cash * deploy_pct
            qty = int(spend // price)
            if qty > 0:
                cash -= qty * price
                shares += qty
                trades.append(
                    {"date": date, "action": "BUY", "price": price, "qty": qty}
                )
        elif signal == 0 and shares > 0:
            cash += shares * price
            trades.append(
                {"date": date, "action": "SELL", "price": price, "qty": shares}
            )
            shares = 0

        portfolio_values.append(cash + shares * price)

    df["Portfolio_Value"] = portfolio_values
    final_value = cash + shares * float(df["Close"].iloc[-1])

    return df, trades, cash, shares, final_value


def performance_metrics(df: pd.DataFrame, trades: list, initial_capital: float, final_value: float):
    total_return_pct = (final_value / initial_capital - 1) * 100

    buy_hold_final = initial_capital / df["Close"].iloc[0] * df["Close"].iloc[-1]
    buy_hold_return_pct = (buy_hold_final / initial_capital - 1) * 100

    equity = df["Portfolio_Value"]
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100

    daily_returns = equity.pct_change().dropna()
    if daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Win rate: pair each SELL with the preceding BUY
    wins, total_closed = 0, 0
    open_buy_price = None
    for t in trades:
        if t["action"] == "BUY":
            open_buy_price = t["price"]
        elif t["action"] == "SELL" and open_buy_price is not None:
            total_closed += 1
            if t["price"] > open_buy_price:
                wins += 1
            open_buy_price = None
    win_rate_pct = (wins / total_closed * 100) if total_closed else 0.0

    return {
        "total_return_pct": total_return_pct,
        "buy_hold_return_pct": buy_hold_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe_ratio": sharpe,
        "num_trades": len(trades),
        "win_rate_pct": win_rate_pct,
    }
