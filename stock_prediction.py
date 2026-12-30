
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Colourful Dashboard Theme
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #10152f, #202b55, #321b50);
    color: white;
}

/* Main title */
h1 {
    color: #00e5ff !important;
    text-align: center;
    font-size: 42px !important;
    font-weight: bold;
}

/* Section headings */
h2, h3 {
    color: #ffd166 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #4527a0, #1565c0);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #64e5ff;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}

/* Metric labels and values */
[data-testid="stMetricLabel"] {
    color: #ffffff !important;
}

[data-testid="stMetricValue"] {
    color: #7cffcb !important;
    font-weight: bold;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(90deg, #dd2476, #ff512f);
    color: white;
    border: 1px solid white;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 2px solid #00e5ff;
    border-radius: 12px;
}

/* Select box */
[data-baseweb="select"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

st.title("📈 Stock Price Prediction System")
st.write("Advanced Machine Learning Based Stock Analysis Dashboard")

companies = {
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS"
}

company = st.selectbox("Select Company", list(companies.keys()))
ticker = companies[company]

if st.button("Predict Stock Price"):

    with st.spinner("Downloading data and training models..."):

        stock = yf.download(ticker, period="5y", progress=False)

        if stock.empty:
            st.error("Unable to download stock data.")
            st.stop()

        if isinstance(stock.columns, pd.MultiIndex):
            stock.columns = stock.columns.get_level_values(0)

        stock = stock.sort_index()

        df = stock[["Open", "High", "Low", "Close", "Volume"]].copy()

        # Feature engineering
        df["Return_1"] = df["Close"].pct_change()
        df["Return_5"] = df["Close"].pct_change(5)
        df["SMA_5"] = df["Close"].rolling(5).mean()
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["Volatility_5"] = df["Return_1"].rolling(5).std()
        df["Volume_Change"] = df["Volume"].pct_change()

        # Target: next trading day's close
        df["Target"] = df["Close"].shift(-1)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        features = [
            "Open", "High", "Low", "Close", "Volume",
            "Return_1", "Return_5", "SMA_5",
            "SMA_20", "SMA_50", "Volatility_5",
            "Volume_Change"
        ]

        X = df[features]
        y = df["Target"]

        split = int(len(df) * 0.8)

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # Models
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            ),
            "Gradient Boosting": HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=42
            )
        }

        results = []
        predictions_dict = {}

        # Naive baseline: tomorrow's close = today's close
        baseline_predictions = X_test["Close"].values

        results.append({
            "Model": "Previous Close Baseline",
            "MAE": mean_absolute_error(y_test, baseline_predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, baseline_predictions)),
            "R2": r2_score(y_test, baseline_predictions)
        })

        for name, model in models.items():

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            predictions_dict[name] = predictions

            results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions)
            })

        results_df = pd.DataFrame(results)

        # Select the model with lowest MAE
        best_name = results_df.loc[
            results_df["MAE"].idxmin(), "Model"
        ]

        if best_name == "Previous Close Baseline":
            next_prediction = float(X.iloc[-1]["Close"])
        else:
            best_model = models[best_name]
            best_model.fit(X, y)
            next_prediction = float(
                best_model.predict(X.iloc[[-1]])[0]
            )

        last_close = float(X.iloc[-1]["Close"])
        change = next_prediction - last_close

    # Dashboard
    st.subheader(f"{company} Stock Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Latest Closing Price", f"₹{last_close:,.2f}")
    col2.metric(
        "Estimated Next Close",
        f"₹{next_prediction:,.2f}",
        f"₹{change:,.2f}"
    )
    col3.metric("Best Model", best_name)

    st.subheader("Model Performance Comparison")
    st.dataframe(results_df.round(3), use_container_width=True)

    st.subheader("MAE Comparison")

    st.bar_chart(
        results_df.set_index("Model")[["MAE"]]
    )

    st.subheader("Actual vs Predicted Prices")

    if best_name != "Previous Close Baseline":
        best_predictions = predictions_dict[best_name]
    else:
        best_predictions = baseline_predictions

    comparison = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": best_predictions
    }, index=y_test.index)

    st.line_chart(comparison)

    st.subheader("Historical Stock Price")
    st.line_chart(stock["Close"])

    st.subheader("Latest Historical Data")
    st.dataframe(stock.tail(10), use_container_width=True)

    st.caption(
        "Educational project only. Stock price predictions are uncertain "
        "and should not be used as investment recommendations."
    )
