
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Application configuration
# -----------------------------

st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Market Prediction Using Machine Learning")

st.write(
    "Predict stock closing prices using historical data "
    "and Machine Learning."
)

st.divider()

# -----------------------------
# 2. Select company
# -----------------------------

stocks = {
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS"
}

company = st.selectbox(
    "Select Stock Company",
    list(stocks.keys())
)

period = st.selectbox(
    "Select Historical Data Period",
    ["2y", "5y", "10y"]
)

# -----------------------------
# 3. Prediction button
# -----------------------------

if st.button("Predict Stock Price", type="primary"):

    with st.spinner("Fetching stock data and training model..."):

        try:
            ticker = stocks[company]

            # Download historical stock data
           raw = yf.download(
    ticker,
    period=period,
    interval="1d",
    auto_adjust=True,
    progress=False,
    threads=False
)

if raw.empty:
    st.error("Unable to fetch stock data. Please try again later.")
    st.stop()

if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

required_columns = ["Close", "Volume"]

if not all(col in raw.columns for col in required_columns):
    st.error("Required stock data is missing.")
    st.stop()

raw = raw[required_columns].copy()
raw = raw.dropna()

            if raw.empty:
                st.error("Stock data unavailable. Please try again.")
                st.stop()

            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            raw = raw[["Close", "Volume"]].copy()
            raw = raw.dropna()

            # -----------------------------
            # 4. Feature engineering
            # -----------------------------

            raw["MA5"] = raw["Close"].rolling(5).mean()
            raw["MA20"] = raw["Close"].rolling(20).mean()

            raw["Target"] = raw["Close"].shift(-1)

            features = ["Close", "Volume", "MA5", "MA20"]

            prepared = raw.dropna()

            X = prepared[features]
            y = prepared["Target"]

            if len(prepared) < 50:
                st.error("Not enough historical data.")
                st.stop()

            # -----------------------------
            # 5. Train and test split
            # -----------------------------

            split = int(len(prepared) * 0.8)

            X_train = X.iloc[:split]
            X_test = X.iloc[split:]

            y_train = y.iloc[:split]
            y_test = y.iloc[split:]

            # -----------------------------
            # 6. Train ML model
            # -----------------------------

            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

            model.fit(X_train, y_train)

            # -----------------------------
            # 7. Evaluate model
            # -----------------------------

            predictions = model.predict(X_test)

            mae = mean_absolute_error(
                y_test, predictions
            )

            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            r2 = r2_score(y_test, predictions)

            # -----------------------------
            # 8. Next day prediction
            # -----------------------------

            latest_features = raw[features].dropna().iloc[[-1]]

if latest_features.empty:
    st.error("Latest stock features are unavailable.")
    st.stop()

next_price = model.predict(latest_features)[0]
            # -----------------------------
            # 9. Display results
            # -----------------------------

            st.success("Prediction completed successfully!")

            st.subheader(f"{company} Stock Prediction")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Next Closing Price",
                f"₹{next_price:,.2f}"
            )

            col2.metric(
                "Mean Absolute Error",
                f"₹{mae:,.2f}"
            )

            col3.metric(
                "R² Score",
                f"{r2:.3f}"
            )

            st.caption(
                "Estimated next trading-day closing price. "
                "Not a guaranteed market outcome."
            )

            # -----------------------------
            # 10. Historical graph
            # -----------------------------

            st.subheader("Historical Stock Prices")

            st.line_chart(raw["Close"])

            # -----------------------------
            # 11. Actual vs predicted graph
            # -----------------------------

            st.subheader("Actual vs Predicted Prices")

            comparison = pd.DataFrame({
                "Actual Price": y_test.values,
                "Predicted Price": predictions
            }, index=y_test.index)

            st.line_chart(comparison)

            # -----------------------------
            # 12. Model information
            # -----------------------------

            st.subheader("Model Information")

            st.write("Algorithm: Random Forest Regressor")
            st.write(f"Training records: {len(X_train)}")
            st.write(f"Testing records: {len(X_test)}")
            st.write(f"RMSE: ₹{rmse:,.2f}")

        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.divider()

st.caption(
    "Developed as a B.Tech Machine Learning Project | "
    "Stock Market Prediction"
)
