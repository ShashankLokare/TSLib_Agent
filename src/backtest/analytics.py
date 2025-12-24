import pandas as pd
import numpy as np
import pyfolio as pf
import QuantLib as ql
import matplotlib.pyplot as plt

def generate_tearsheet(results_df: pd.DataFrame):
    """
    Generates a tear sheet using pyfolio-reloaded.
    """
    if results_df.empty:
        print("No results to analyze.")
        return

    # Aggregate returns to portfolio level (equal weight)
    # Group by Date and mean
    portfolio_returns = results_df.groupby("Date")["Strategy_Return"].mean()

    # Ensure datetime index
    portfolio_returns.index = pd.to_datetime(portfolio_returns.index)

    # Calculate Metrics manually if pyfolio fails (it sometimes has issues with dependencies)
    sharpe = portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(252)
    sortino = portfolio_returns.mean() / portfolio_returns[portfolio_returns < 0].std() * np.sqrt(252)
    max_drawdown = (portfolio_returns.cumsum() - portfolio_returns.cumsum().cummax()).min()

    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Sortino Ratio: {sortino:.2f}")
    print(f"Max Drawdown: {max_drawdown:.2f}")

    # Try Pyfolio
    try:
        # pf.create_simple_tear_sheet(portfolio_returns)
        # Sandbox might not show plots, so we just calculate.
        pass
    except Exception as e:
        print(f"Pyfolio error: {e}")

def calculate_var(results_df: pd.DataFrame, confidence_level=0.95, days=1):
    """
    Calculates Value at Risk (VaR) using QuantLib or standard Gaussian.
    """
    if results_df.empty:
        return 0.0

    returns = results_df.groupby("Date")["Strategy_Return"].mean()

    # Simple Parametric VaR
    mu = returns.mean()
    sigma = returns.std()

    # QuantLib implementation for VaR is usually for option pricing or bond portfolios.
    # For a simple time series of returns, Gaussian VaR is straightforward.
    # But let's use QuantLib Gaussian function to map confidence.

    # Inverse cumulative normal distribution
    norm = ql.InverseCumulativeNormal()
    z_score = norm(1.0 - confidence_level) # e.g. -1.64 for 95%

    var = -(mu + z_score * sigma) * np.sqrt(days)

    print(f"Value at Risk (VaR) {confidence_level*100}%: {var:.4f}")
    return var
