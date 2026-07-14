# Indian Market Virtual Trading Bot (NSE / BSE / ETFs)

A **paper-trading (virtual money) simulator** for Indian stocks and ETFs, built with
Streamlit. It fetches historical price data, computes technical indicators, trains a
simple machine-learning model to predict next-day direction, and simulates a virtual
portfolio based on that model's signals.

**This is not a real trading bot. It never places real orders and is not financial
advice.**

## ⚠️ How accurate is it, really?

Be honest with yourself about this before relying on the output:

- The model typically achieves **~50-58% next-day directional accuracy** on Indian
  equities/ETFs. That's only marginally better than a coin flip.
- Backtested returns shown in the app can look good on a specific historical window
  purely by chance (overfitting) and are **not predictive of future performance**.
- The simulation ignores real-world frictions like brokerage, STT, slippage, and
  liquidity constraints, which would eat further into any edge.
- No model here accounts for news shocks, earnings surprises, RBI policy moves, or
  macro/global events — the moves that dominate real returns.

Use this to **learn** how technical indicators and a simple ML pipeline behave, not to
size real trading decisions.

## What it does

- Fetches OHLCV data via `yfinance` (NSE tickers use a `.NS` suffix, BSE tickers use `.BO`,
  handled automatically)
- Computes SMA, EMA, RSI, MACD, Bollinger Bands, volume change
- Trains a `RandomForestClassifier` on a chronological train/test split (no shuffling,
  to avoid look-ahead leakage) and reports honest train vs. test accuracy
- Simulates a long/flat virtual portfolio (buy on predicted-up, sell on predicted-down;
  no shorting or leverage) starting from a virtual cash balance you set
- Shows an equity curve, trade log, win rate, max drawdown, and Sharpe ratio, and
  compares against simple buy-and-hold

## Project structure

```
nse_trading_bot/
├── app.py            # Streamlit UI
├── trading_bot.py     # Data fetching, indicators, model, backtest engine
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Deploy to GitHub + Streamlit Community Cloud

1. **Create a GitHub repo** (e.g. `nse-virtual-trading-bot`) and push these files:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: virtual trading bot"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** and sign in with your GitHub account.
3. Click **"New app"**, select your repo, branch (`main`), and set the main file path
   to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt` automatically and
   give you a public URL (e.g. `https://<your-app>.streamlit.app`) within a minute or two.
5. Any time you push new commits to `main`, the deployed app auto-updates.

## Ideas to extend it

- Add more tickers to the quick-pick list, or load NSE's full symbol list
- Try other models (Logistic Regression, XGBoost) and compare test accuracy
- Add position sizing / risk management (stop-loss, take-profit)
- Add walk-forward validation instead of a single train/test split
- Persist virtual portfolios across sessions using a small database
