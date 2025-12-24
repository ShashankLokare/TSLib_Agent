import pmdarima as pm
import numpy as np
from darts import TimeSeries
from typing import List, Optional
import warnings

# Suppress pmdarima warnings for cleaner output
warnings.filterwarnings("ignore")

class HybridForecaster:
    def __init__(self, global_model, scaler):
        """
        global_model: Pre-trained GlobalForecaster (TiDEModel)
        scaler: The Scaler used for the global model
        """
        self.global_model = global_model
        self.scaler = scaler
        self.arima_models = {} # Store ARIMA model per series index/ticker

    def fit_residuals(self, series: List[TimeSeries], covariates: List[TimeSeries], val_series: List[TimeSeries] = None):
        """
        1. Predicts in-sample (or validation) using Global Model.
        2. Calculates residuals.
        3. Fits Auto-ARIMA on residuals for each series.

        Note: Calculating in-sample predictions for TiDE might be tricky without a proper backtest setup,
        so we will use the end of the series for residual fitting.

        For this simplified implementation, we will assume 'series' is the training data,
        and we will perform a 'historical forecast' on the last portion of it to get residuals,
        or we can just fit ARIMA on the errors of the validation set if provided.
        """
        print("Fitting Residuals with Auto-ARIMA...")

        # To get residuals, we need predictions.
        # We'll do a historical forecast on the last window for each series.
        # This is computationally expensive for 50 tickers * sliding window.
        # We will simplify: Predict the last point (or few points) and fit ARIMA on that error?
        # No, ARIMA needs a series of residuals.

        # Better approach for Sandbox:
        # We won't re-train the global model here (it's fixed).
        # We will just assume the global model has some error structure.
        # We will run a historical forecast on the last 60 days.

        forecast_horizon = 1
        stride = 1
        retrain = False
        start = -60 # Last 60 points

        for i, ts in enumerate(series):
            cov = covariates[i]

            try:
                # Historical forecast (backtest) on the training data to get residuals
                # Note: historical_forecasts expects the model to be compatible. TiDE is.
                # However, this can be slow.

                # Let's try to get only the last few residuals for fitting ARIMA.
                # Actually, AutoARIMA needs a decent history.

                # Alternative: Just predict the next step, observe the residual (if we were online).
                # But here we are building a pipeline.

                # Let's use the 'residuals' from the model on the provided data.
                # Since TiDE is a global model, we can just run predict() on the recent past if we set up the input appropriately.

                # Simplified:
                # 1. Get historical forecasts for the last 30 days manually to avoid API issues
                # We want predictions for [T-30, T-29, ..., T-1]
                # TiDE requires input_chunk_length. We need to ensure we have enough history.

                lookback = 30
                if len(ts) < self.global_model.input_chunk_length + lookback:
                    raise ValueError("Not enough history for hybrid fit")

                residuals_list = []

                # We iterate to generate one-step ahead forecasts
                # This is a bit slow but robust
                # We can optimize by creating a batch of shifted series, but loop is safer for now.

                for k in range(lookback):
                    # We want to predict time T - lookback + k + 1
                    # Using history up to T - lookback + k
                    split_point = len(ts) - lookback + k

                    # History for prediction
                    ts_hist = ts[:split_point]
                    cov_hist = cov[:split_point]

                    # Predict n=1
                    pred = self.global_model.model.predict(n=1, series=ts_hist, past_covariates=cov_hist, verbose=False)

                    # Actual value
                    actual = ts[split_point]

                    # Residual
                    res = actual.values()[0][0] - pred.values()[0][0]
                    residuals_list.append(res)

                # 3. Fit Auto-ARIMA on residuals
                res_values = np.array(residuals_list)

                # Fit ARIMA
                arima = pm.auto_arima(res_values, seasonal=False, error_action='ignore', suppress_warnings=True)
                self.arima_models[i] = arima

            except Exception as e:
                print(f"Warning: Failed to fit ARIMA for series {i}: {e}")
                self.arima_models[i] = None

        print("Residual fitting complete.")

    def predict(self, n: int, series: List[TimeSeries], covariates: List[TimeSeries]) -> List[TimeSeries]:
        """
        1. Predict using Global Model.
        2. Predict residuals using ARIMA.
        3. Add residuals to Global Model prediction.
        """
        # Global model prediction (in scaled space)
        global_preds = self.global_model.predict(n, series, covariates)

        final_preds = []

        for i, pred in enumerate(global_preds):
            arima = self.arima_models.get(i)

            if arima:
                # Predict residuals
                res_pred = arima.predict(n_periods=n)

                # Add to global prediction
                # Create a TimeSeries for residual prediction to match 'pred'
                res_ts = TimeSeries.from_times_and_values(pred.time_index, res_pred)

                combined = pred + res_ts
                final_preds.append(combined)
            else:
                final_preds.append(pred)

        return final_preds
