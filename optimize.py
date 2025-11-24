import pandas as pd
import numpy as np
from strategy import DualClassArbitrage
from backtest import Backtester
from analysis import calculate_metrics

def grid_search(data):
    """
    Performs a grid search to find the best parameters for the strategy.
    
    Args:
        data (pd.DataFrame): Historical price data.
        
    Returns:
        dict: Best parameters and their performance metrics.
    """
    windows = [10, 20, 30, 40, 50, 60]
    entry_thresholds = [1.0, 1.5, 2.0, 2.5, 3.0]
    exit_thresholds = [0.0, 0.5, -0.5]
    
    best_sharpe = -np.inf
    best_params = None
    best_metrics = None
    
    print(f"Starting grid search over {len(windows) * len(entry_thresholds) * len(exit_thresholds)} combinations...")
    
    for window in windows:
        for entry in entry_thresholds:
            for exit in exit_thresholds:
                # Skip invalid combinations if any (e.g. exit > entry for mean reversion logic? 
                # Actually entry is absolute Z, exit is absolute Z usually, but here exit is raw Z.
                # Long Entry: Z < -Entry. Long Exit: Z >= -Exit.
                # Short Entry: Z > Entry. Short Exit: Z <= Exit.
                # We need -Entry < -Exit => Entry > Exit.
                # And Entry > Exit.
                # So Entry must be strictly greater than Exit.
                if entry <= exit:
                    continue
                
                strategy = DualClassArbitrage(window=window, entry_threshold=entry, exit_threshold=exit)
                signals = strategy.generate_signals(data)
                
                backtester = Backtester(initial_capital=100000, transaction_cost_pct=0.0005)
                portfolio = backtester.run_backtest(data, signals)
                
                metrics = calculate_metrics(portfolio)
                
                if metrics['Sharpe Ratio'] > best_sharpe:
                    best_sharpe = metrics['Sharpe Ratio']
                    best_params = {'window': window, 'entry_threshold': entry, 'exit_threshold': exit}
                    best_metrics = metrics
                    
    print("\nBest Parameters Found:")
    print(best_params)
    print("Best Metrics:")
    print(best_metrics)
    
    return best_params

if __name__ == "__main__":
    from data_loader import fetch_data
    tickers = ['GOOG', 'GOOGL']
    start_date = '2020-01-01'
    end_date = '2023-12-31'
    data = fetch_data(tickers, start_date, end_date)
    grid_search(data)
