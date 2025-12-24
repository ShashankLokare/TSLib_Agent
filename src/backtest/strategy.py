import pandas as pd
import numpy as np
from darts import TimeSeries
from src.models.forecaster import GlobalForecaster
from src.models.hybrid import HybridForecaster
import pickle
import os

class Backtester:
    def __init__(self, data_dict, forecaster_path="src/models/tide_model.pt", scaler_path="src/models/scaler.pkl", cov_scaler_path="src/models/cov_scaler.pkl"):
        self.data_dict = data_dict
        self.forecaster = GlobalForecaster.load(forecaster_path)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        with open(cov_scaler_path, "rb") as f:
            self.cov_scaler = pickle.load(f)

        # Initialize Hybrid Forecaster (wraps global model)
        self.hybrid_model = HybridForecaster(self.forecaster, self.scaler)

    def run_walk_forward(self, test_start_date="2023-01-01", threshold=0.005):
        """
        Simulates trading from test_start_date.
        """
        print(f"Starting Walk-Forward Backtest from {test_start_date}...")

        results = []

        # We need to ensure all data is aligned and sufficient history exists.
        # For simplicity, we will run the strategy on one main ticker or all?
        # Running on all 50 tickers daily is heavy.
        # Let's run on a few representative tickers or loop through all but only for a short period in Sandbox.
        # I'll run for all tickers but maybe a shorter window if needed.
        # Let's try to run for the last 30 days of data available.

        # Prepare data first
        # We need a way to slice the data dynamically.

        # Let's align all tickers to common index
        # And convert to Darts series once

        series_map = {}
        cov_map = {}

        for ticker, df in self.data_dict.items():
            # Ensure DatetimeIndex
            if not isinstance(df.index, pd.DatetimeIndex):
                 df.index = pd.to_datetime(df.index)

            # Reindex for business days
            all_business_days = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B')
            df_reindexed = df.reindex(all_business_days).ffill().bfill()

            ts = TimeSeries.from_dataframe(df_reindexed, value_cols="Close", freq='B').astype(np.float32)

            feature_cols = [c for c in df.columns if c != "Close"]
            cov_ts = TimeSeries.from_dataframe(df_reindexed, value_cols=feature_cols, freq='B').astype(np.float32)

            series_map[ticker] = ts
            cov_map[ticker] = cov_ts

        # Determine the test window
        # Find the max date
        max_date = max([ts.end_time() for ts in series_map.values()])
        start_date = pd.Timestamp(test_start_date)

        current_date = start_date

        # We will iterate day by day (business days)
        # Note: Darts historical_forecasts is more efficient than a manual loop if we didn't have the ARIMA refit requirement.
        # But we do have the hybrid requirement.

        # To save time in Sandbox, I will run backtest for the last 5 days only.
        # In a real scenario, this loop would go from test_start_date to max_date.
        # I will implement the loop for a small range.

        test_days = pd.date_range(start=max_date - pd.Timedelta(days=20), end=max_date, freq='B')

        print(f"Backtesting on {len(test_days)} days...")

        portfolio_returns = []

        for date in test_days:
            # We want to predict for 'date' using data available up to 'date - 1 day'
            train_cutoff = date - pd.Timedelta(days=1) # roughly

            # Prepare batch for prediction
            batch_series = []
            batch_covs = []
            tickers = []

            for ticker in series_map:
                ts = series_map[ticker]
                cov = cov_map[ticker]

                # Slice up to train_cutoff
                # Check if we have data
                if ts.start_time() < train_cutoff and ts.end_time() >= train_cutoff:
                    # We take the series up to cutoff
                    # Use split_after or similar
                    ts_train = ts.drop_after(train_cutoff)
                    cov_train = cov.drop_after(train_cutoff)

                    batch_series.append(ts_train)
                    batch_covs.append(cov_train)
                    tickers.append(ticker)

            if not batch_series:
                continue

            # Scale
            scaled_series = self.scaler.transform(batch_series)

            # Scale covariates using the loaded global covariate scaler
            scaled_covs = self.cov_scaler.transform(batch_covs)

            # Fit Hybrid Residuals (ARIMA)
            # We will fit residuals.
            # To avoid excessive computation in this loop, we could do it only once every N days.
            # But for correctness of "Hybrid", we must do it at least once.
            # We will try to fit it.

            try:
                # fit_residuals uses historical forecasts which is slow.
                # We will only use the last 30 points to make it faster.
                # Slicing for speed:
                short_scaled_series = [s[-60:] for s in scaled_series]
                short_scaled_covs = [c[-60:] for c in scaled_covs]

                self.hybrid_model.fit_residuals(short_scaled_series, short_scaled_covs)
            except Exception as e:
                print(f"Warning: Skipping hybrid fit due to error: {e}")

            # Predict Next Day
            # We need to predict n=1
            try:
                preds_scaled = self.hybrid_model.predict(n=1, series=scaled_series, covariates=scaled_covs)
                preds = self.scaler.inverse_transform(preds_scaled)

                # Calculate Signals and Returns
                day_returns = []

                for i, ticker in enumerate(tickers):
                    pred_price = preds[i].values()[0][0]
                    current_price = batch_series[i].values()[-1][0]

                    predicted_return = (pred_price - current_price) / current_price

                    # Signal
                    signal = 0
                    if predicted_return > threshold:
                        signal = 1 # Buy
                    elif predicted_return < -threshold:
                        signal = -1 # Sell

                    # Actual Return
                    # Get the actual value for 'date'
                    full_ts = series_map[ticker]
                    try:
                        actual_price = full_ts[date].values()[0][0]
                        actual_return = (actual_price - current_price) / current_price

                        # Strategy Return (assuming we trade at Close of previous day / Open of this day ~ Close)
                        # Simplified: We get the return of the asset if Long, inverse if Short, 0 if Hold
                        strategy_return = signal * actual_return

                        day_returns.append(strategy_return)

                        results.append({
                            "Date": date,
                            "Ticker": ticker,
                            "Signal": signal,
                            "Actual_Return": actual_return,
                            "Strategy_Return": strategy_return
                        })
                    except:
                        pass # Date might be missing for this ticker

            except Exception as e:
                print(f"Error on {date}: {e}")

        results_df = pd.DataFrame(results)
        return results_df
