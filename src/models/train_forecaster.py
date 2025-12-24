import pickle
import os
import pandas as pd
from src.models.forecaster import GlobalForecaster
from darts import TimeSeries

DATA_PATH = "src/data/processed_data.pkl"
MODEL_PATH = "src/models/tide_model.pt"
PREDICTIONS_PATH = "src/models/predictions.pkl"

def main():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Run data pipeline first.")
        return

    with open(DATA_PATH, "rb") as f:
        data_dict = pickle.load(f)

    forecaster = GlobalForecaster(input_chunk_length=60, output_chunk_length=1)

    # Prepare data
    print("Preparing TimeSeries data...")
    series, covariates = forecaster.prepare_data(data_dict)

    # Split into train/val for proper backtesting setup.
    # We will train on data up to 2024-12-31, so the backtest (starting 2025-01-01) is valid.

    train_cutoff = pd.Timestamp("2024-12-31")

    train_series = []
    train_covariates = []

    for s in series:
        if s.end_time() > train_cutoff:
            train_series.append(s.drop_after(train_cutoff))
        else:
            train_series.append(s)

    for c in covariates:
        if c.end_time() > train_cutoff:
            train_covariates.append(c.drop_after(train_cutoff))
        else:
            train_covariates.append(c)

    # We also need to refit the Scaler on training data ONLY.
    # The 'forecaster.prepare_data' fitted the scaler on everything.
    # We should refit it here.

    # Extract values from train_series to fit scaler
    forecaster.scaler.fit(train_series)

    # Transform training series
    train_series_scaled = forecaster.scaler.transform(train_series)

    # We also need to handle covariates scaler.
    # In the current 'prepare_data' implementation, it fits a new scaler internally and discards it (or saves to self.cov_scaler).
    # We need to ensure we have a scaler for covariates fitted on training data.

    # Let's refit the covariate scaler
    forecaster.cov_scaler.fit(train_covariates)
    train_covariates_scaled = forecaster.cov_scaler.transform(train_covariates)

    print(f"Training Global TiDEModel on data up to {train_cutoff}...")
    forecaster.train(train_series_scaled, train_covariates_scaled)

    print(f"Saving model to {MODEL_PATH}...")
    forecaster.save(MODEL_PATH)

    # Save predictions/scaler for next steps if needed, or just rely on the model file.
    # I'll save the scaler too so we can use it later.
    with open("src/models/scaler.pkl", "wb") as f:
        pickle.dump(forecaster.scaler, f)

    # Also save the covariate scaler!
    with open("src/models/cov_scaler.pkl", "wb") as f:
        pickle.dump(forecaster.cov_scaler, f)

    print("Global Forecasting Model step completed.")

if __name__ == "__main__":
    main()
