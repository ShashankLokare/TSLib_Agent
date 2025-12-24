import pandas as pd
import numpy as np
from darts import TimeSeries
from darts.models import TiDEModel
from darts.dataprocessing.transformers import Scaler
from typing import Dict, Tuple, List
import pickle
import os

class GlobalForecaster:
    def __init__(self, input_chunk_length=30, output_chunk_length=1):
        self.input_chunk_length = input_chunk_length
        self.output_chunk_length = output_chunk_length
        self.model = TiDEModel(
            input_chunk_length=self.input_chunk_length,
            output_chunk_length=self.output_chunk_length,
            n_epochs=10, # Kept low for sandbox environment speed, increase for production
            batch_size=32,
            optimizer_kwargs={"lr": 1e-3},
            random_state=42,
            pl_trainer_kwargs={"accelerator": "cpu"} # Ensure CPU usage for sandbox
        )
        self.scaler = Scaler()

    def prepare_data(self, data_dict: Dict[str, pd.DataFrame], target_col="Close") -> Tuple[List[TimeSeries], List[TimeSeries]]:
        """
        Converts dictionary of DataFrames to Darts TimeSeries objects.
        Normalizes data globally or per series (here per series for simplicity in handling different price scales).
        """
        series_list = []
        covariates_list = []

        for ticker, df in data_dict.items():
            # Create TimeSeries for target
            # Use freq=None to infer, or allow it to be None if not perfectly regular business days
            # fill_missing_dates=True attempts to fill gaps. 'B' implies business days.
            # Stock data often has holidays which are not standard 'B' gaps (like public holidays).
            # Darts is strict about frequency.
            # We will use integer index if date frequency is problematic, or let Darts infer 'D' and fill gaps.
            # Let's try letting Darts infer frequency first, but if that fails, we might need to reindex.

            # Ensuring the dataframe has a datetime index
            if not isinstance(df.index, pd.DatetimeIndex):
                 df.index = pd.to_datetime(df.index)

            # Reindex to full business range to handle holidays properly
            all_business_days = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B')
            df_reindexed = df.reindex(all_business_days)
            # Forward fill missing data (holidays)
            df_reindexed = df_reindexed.ffill().bfill() # bfill for start if needed

            ts = TimeSeries.from_dataframe(df_reindexed, value_cols=target_col, freq='B')

            # Create TimeSeries for covariates (features)
            # Exclude target column
            feature_cols = [c for c in df.columns if c != target_col]
            cov_ts = TimeSeries.from_dataframe(df_reindexed, value_cols=feature_cols, freq='B')

            # Fill NaNs that might have been introduced by fill_missing_dates
            ts = ts.astype(np.float32)
            cov_ts = cov_ts.astype(np.float32)

            series_list.append(ts)
            covariates_list.append(cov_ts)

        # Scale the data
        # Note: In a true global model we might scale globally, but stock prices vary wildly.
        # Scaler fits on each series independently by default which is what we want for prices.
        scaled_series = self.scaler.fit_transform(series_list)

        # We also need to scale covariates
        scaler_cov = Scaler()
        scaled_covariates = scaler_cov.fit_transform(covariates_list)

        self.cov_scaler = scaler_cov # Save for inverse transform if needed (unlikely for covariates)

        return scaled_series, scaled_covariates

    def train(self, series: List[TimeSeries], covariates: List[TimeSeries]):
        """
        Trains the global model on the provided series.
        """
        print("Training Global TiDEModel...")
        # Using past_covariates because RSI, MACD etc are derived from past prices.
        # They are not known in the future (unless we forecast them recursively, but standard practice is past_covariates for these).
        self.model.fit(series, past_covariates=covariates)
        print("Training complete.")

    def predict(self, n: int, series: List[TimeSeries], covariates: List[TimeSeries]) -> List[TimeSeries]:
        """
        Predicts n steps ahead for all series.
        """
        return self.model.predict(n=n, series=series, past_covariates=covariates)

    def save(self, path: str):
        self.model.save(path)

    @staticmethod
    def load(path: str):
        return TiDEModel.load(path)
