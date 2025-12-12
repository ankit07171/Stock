import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import plotly.graph_objects as go
import io

st.set_page_config(page_title="Stock Analysis & Prediction", layout="wide")

# -----------------------
# Helper functions
# -----------------------
@st.cache_data
def fetch_data(symbol: str, period: str = "1y", interval: str = "1d"):
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    if df.empty:
        raise ValueError("No data found for symbol/period combination.")
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    return df

def add_technical_indicators(df: pd.DataFrame):
    df = df.copy()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    # MACD
    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    return df

def create_lag_features(series: pd.Series, n_lags: int):
    """
    Create a DataFrame where each row contains lagged values of the series:
    X: [t-1, t-2, ..., t-n_lags], y: t
    """
    df = pd.DataFrame(series)
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df['Close'].shift(lag)
    df = df.dropna().copy()
    X = df[[f"lag_{lag}" for lag in range(1, n_lags + 1)]].values
    y = df['Close'].values
    return X, y, df.index

def forecast_iterative(model, last_window: np.ndarray, n_forecast: int):
    """
    Iteratively predict next n_forecast values using last_window as the most recent lag inputs.
    last_window: shape (n_lags,) latest observed lag values (most recent first: t-1, t-2,...).
    """
    preds = []
    window = last_window.copy()
    for _ in range(n_forecast):
        x = window.reshape(1, -1)
        next_pred = model.predict(x)[0]
        preds.append(next_pred)
        # shift window: drop oldest lag, prepend next_pred
        window = np.roll(window, 1)
        window[0] = next_pred
    return np.array(preds)

def plot_price_with_indicators(df: pd.DataFrame, symbol: str):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    ))
    # overlays
    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(width=1)))
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(width=1)))
    if 'EMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], name='EMA 20', line=dict(width=1, dash='dot')))

    fig.update_layout(title=f"{symbol} — Price with Moving Averages", xaxis_rangeslider_visible=False, height=500)
    st.plotly_chart(fig, use_container_width=True)

def plot_rsi(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI'))
    fig.add_hline(y=70, line_dash="dash", line_color="red")
    fig.add_hline(y=30, line_dash="dash", line_color="green")
    fig.update_layout(title="Relative Strength Index (RSI)", height=250)
    st.plotly_chart(fig, use_container_width=True)

def plot_macd(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], name='MACD'))
    fig.add_trace(go.Scatter(x=df.index, y=df['Signal'], name='Signal'))
    fig.update_layout(title="MACD & Signal", height=250)
    st.plotly_chart(fig, use_container_width=True)

def create_download_link(df: pd.DataFrame, filename: str = "data.csv"):
    csv = df.to_csv(index=True).encode('utf-8')
    return csv

# -----------------------
# UI
# -----------------------
st.title("📈 Stock Analysis & Simple Predictions")
st.markdown("Enter a ticker, pick a period & interval, view indicators, interactive charts, and a simple forecast.")

with st.sidebar:
    symbol = st.text_input("Ticker symbol (example: AAPL, MSFT, TSLA)", value="AAPL", max_chars=10)
    period = st.selectbox("History period", options=["1mo","3mo","6mo","1y","2y","5y","10y"], index=3)
    interval = st.selectbox("Interval", options=["1d","1wk","1mo","60m","30m"], index=0)
    show_raw = st.checkbox("Show raw data table", value=False)
    n_lags = st.slider("Lags for prediction model", 3, 30, 10)
    forecast_horizon = st.slider("Forecast days", 1, 60, 7)
    retrain_pct = st.slider("Train-fraction (use more history for training)", 50, 95, 80)
    run_prediction = st.button("Run prediction")

# fetch
try:
    df = fetch_data(symbol, period=period, interval=interval)
except Exception as e:
    st.error(f"Error fetching data: {e}")
    st.stop()

df_ind = add_technical_indicators(df)

col1, col2 = st.columns([3,1])

with col1:
    plot_price_with_indicators(df_ind, symbol)

with col2:
    # show quick stats
    latest = df.iloc[-1]
    st.metric(label="Close", value=f"{latest['Close']:.2f}")
    st.metric(label="Open", value=f"{latest['Open']:.2f}")
    st.metric(label="High", value=f"{latest['High']:.2f}")
    st.metric(label="Low", value=f"{latest['Low']:.2f}")
    st.metric(label="Volume", value=f"{int(latest['Volume']):,}")

st.markdown("---")
# RSI and MACD
plot_rsi(df_ind)
plot_macd(df_ind)

if show_raw:
    st.dataframe(df_ind.tail(200))

# Prediction block
st.markdown("## 🔮 Simple forecast (lagged linear regression)")
st.markdown(
    "This model uses the previous N lags (lag_1..lag_N) of Close price as features and trains a linear regression "
    "to predict the next Close. This is a simple baseline — not a production-grade predictor."
)

if run_prediction:
    # prepare data for model
    X, y, idx = create_lag_features(df_ind[['Close']].rename(columns={'Close':'Close'}), n_lags)
    if len(X) < 50:
        st.warning("Not enough data points for reliable training. Try increasing history (period) or decreasing lags.")
    else:
        # split by time (not random)
        split = int(len(X) * retrain_pct / 100)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred_test = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred_test)
        st.write(f"Test MSE: {mse:.4f}")

        # build last window (most recent values lag_1..lag_n)
        last_values = df_ind['Close'].values[-n_lags:][::-1]  # we need [t-1, t-2...]
        preds = forecast_iterative(model, last_values, forecast_horizon)

        # create dates for forecast (business days based on original index freq)
        last_date = df_ind.index[-1]
        # increment by 1 day; if original interval is weekly/monthly, the increments still reasonable
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=forecast_horizon)
        forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Predicted_Close": preds
        }).set_index('Date')

        st.subheader("Forecast table")
        st.dataframe(forecast_df)

        # plot forecast overlayed on historical close
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_ind.index, y=df_ind['Close'], name='Historical Close'))
        fig.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['Predicted_Close'], name='Forecast', line=dict(dash='dot')))
        fig.update_layout(title=f"{symbol} — Historical Close + Forecast", height=450)
        st.plotly_chart(fig, use_container_width=True)

        # download
        csv_bytes = create_download_link(forecast_df.reset_index(), filename=f"{symbol}_forecast.csv")
        st.download_button(label="Download forecast as CSV", data=csv_bytes, file_name=f"{symbol}_forecast.csv", mime="text/csv")

        # show model coefficients
        coeffs = model.coef_
        coef_df = pd.DataFrame({
            'lag': [f'lag_{i}' for i in range(1, n_lags+1)],
            'coef': coeffs
        }).sort_values(by='lag')
        st.subheader("Model coefficients (lag contributions)")
        st.table(coef_df.style.format({"coef":"{:.6f}"}))

else:
    st.info("Configure model options in the sidebar and click **Run prediction** to train & forecast.")

# Export historical data
st.markdown("---")
st.markdown("### Export historical data")
buf = io.BytesIO()
df_ind.to_csv(buf)
buf.seek(0)
st.download_button("Download historical CSV", data=buf, file_name=f"{symbol}_history.csv", mime="text/csv")

st.markdown("----")
st.caption("Simple baseline forecast. For production-grade forecasting, consider more advanced models (ARIMA/SARIMA, Prophet, LSTM/Transformer) and robust backtesting.")
