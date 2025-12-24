import os
import pickle
from src.data.loader import download_nifty50_data, download_vix_data
from src.data.features import process_all_tickers

DATA_DIR = "src/data"
OUTPUT_FILE = os.path.join(DATA_DIR, "processed_data.pkl")

def main():
    print("Starting data pipeline...")

    # 1. Download Data
    # For a real institutional pipeline we might want more history, but for this task 2020 is fine to be quick
    start_date = "2020-01-01"

    print("Downloading India VIX...")
    vix_df = download_vix_data(start_date=start_date)

    print("Downloading Nifty 50 tickers...")
    nifty_data = download_nifty50_data(start_date=start_date)

    # 2. Process Features
    print("Processing features...")
    processed_data = process_all_tickers(nifty_data, vix_df)

    # 3. Save Data
    print(f"Saving processed data to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(processed_data, f)

    print("Data pipeline completed.")

if __name__ == "__main__":
    main()
