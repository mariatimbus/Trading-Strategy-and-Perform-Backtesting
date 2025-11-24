import yfinance as yf
import pandas as pd

def fetch_data(tickers, start_date, end_date):
    """
    Fetches historical adjusted close prices for the given tickers.
    
    Args:
        tickers (list): List of ticker symbols (e.g., ['GOOG', 'GOOGL']).
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.
        
    Returns:
        pd.DataFrame: DataFrame containing adjusted close prices.
    """
    print(f"Fetching data for {tickers} from {start_date} to {end_date}...")
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)['Adj Close']
    
    # Ensure data is sorted by date
    data = data.sort_index()
    
    # Handle missing values if any (forward fill then backward fill)
    data = data.ffill().bfill()
    
    return data
