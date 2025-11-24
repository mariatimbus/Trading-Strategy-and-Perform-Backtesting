import pandas as pd
from data_loader import fetch_data
from strategy import DualClassArbitrage
from bollinger_strategy import BollingerBandStrategy
from backtest import Backtester
from analysis import calculate_metrics

def main():
    tickers = ['GOOG', 'GOOGL']
    start_date = '2020-01-01'
    end_date = '2023-12-31'
    
    data = fetch_data(tickers, start_date, end_date)
    test_data = data.loc['2023-01-01':]
    
    backtester = Backtester(initial_capital=100000, transaction_cost_pct=0.0005)
    
    # Dual Class Arbitrage
    arb_strategy = DualClassArbitrage(window=50, entry_threshold=1.5, exit_threshold=0.5)
    arb_signals = arb_strategy.generate_signals(test_data)
    arb_portfolio = backtester.run_backtest(test_data, arb_signals)
    arb_metrics = calculate_metrics(arb_portfolio)
    print("Arbitrage Metrics:")
    print(arb_metrics)
    
    # Bollinger Bands
    goog_price_test = test_data['GOOG']
    bb_strategy = BollingerBandStrategy(window=20, num_std=2.0)
    bb_signals = bb_strategy.generate_signals(goog_price_test)
    bb_portfolio = backtester.run_backtest(goog_price_test, bb_signals)
    bb_metrics = calculate_metrics(bb_portfolio)
    print("Bollinger Band Metrics:")
    print(bb_metrics)

if __name__ == "__main__":
    main()
