import pandas as pd
from data_loader import fetch_data
from strategy import DualClassArbitrage
from bollinger_strategy import BollingerBandStrategy
from rl_agent import train_agent, predict_agent
from backtest import Backtester
from analysis import calculate_metrics, plot_performance

def main():
    # 1. Configuration
    tickers = ['GOOG', 'GOOGL']
    start_date = '2020-01-01'
    end_date = '2023-12-31'
    
    # 2. Fetch Data
    print("Step 1: Fetching Data...")
    data = fetch_data(tickers, start_date, end_date)
    print(f"Data fetched: {data.shape[0]} rows.")
    
    # Split Data for RL
    # Train: 2020-2022
    # Test: 2023
    train_data = data.loc[:'2022-12-31']
    test_data = data.loc['2023-01-01':]
    
    print(f"Train Data: {train_data.shape[0]} rows. Test Data: {test_data.shape[0]} rows.")
    
    backtester = Backtester(initial_capital=100000, transaction_cost_pct=0.0005)
    
    # --- Strategy 1: Dual Class Arbitrage (Optimized) ---
    print("\n--- Strategy 1: Dual Class Arbitrage ---")
    arb_strategy = DualClassArbitrage(window=50, entry_threshold=1.5, exit_threshold=0.5)
    # Generate signals on full data but we focus on test period for fair comparison?
    # Or we can run on full data and slice results.
    # Let's run on Test Data for comparison.
    arb_signals = arb_strategy.generate_signals(test_data)
    arb_portfolio = backtester.run_backtest(test_data, arb_signals)
    
    arb_metrics = calculate_metrics(arb_portfolio)
    print("Arbitrage Metrics (Test Period):")
    for k, v in arb_metrics.items():
        print(f"{k}: {v:.4f}")
        
    # --- Strategy 2: Bollinger Bands (GOOG) ---
    print("\n--- Strategy 2: Bollinger Bands (GOOG) ---")
    goog_price_test = test_data['GOOG']
    
    bb_strategy = BollingerBandStrategy(window=20, num_std=2.0)
    bb_signals = bb_strategy.generate_signals(goog_price_test)
    bb_portfolio = backtester.run_backtest(goog_price_test, bb_signals)
    
    bb_metrics = calculate_metrics(bb_portfolio)
    print("Bollinger Band Metrics (Test Period):")
    for k, v in bb_metrics.items():
        print(f"{k}: {v:.4f}")
        
    # --- Strategy 3: Reinforcement Learning ---
    print("\n--- Strategy 3: Reinforcement Learning ---")
    print("Training RL Agent on 2020-2022 data...")
    # RL needs single asset usually unless we design env for pairs.
    # Let's train on GOOG for simplicity to compare with BB.
    # Or we can train on the Spread? 
    # The prompt says "Building your own algorithm to trade a particular financial product".
    # Let's stick to GOOG to compare with BB directly.
    
    train_df = pd.DataFrame(train_data['GOOG'])
    test_df = pd.DataFrame(test_data['GOOG'])
    
    model = train_agent(train_df, total_timesteps=50000)
    
    print("Running RL Agent on Test Data (2023)...")
    rl_signals = predict_agent(model, test_df)
    rl_portfolio = backtester.run_backtest(test_df, rl_signals)
    
    rl_metrics = calculate_metrics(rl_portfolio)
    print("RL Agent Metrics (Test Period):")
    for k, v in rl_metrics.items():
        print(f"{k}: {v:.4f}")

    # --- Strategy 4: Sector-Based Pairs Trading (PEP vs KO) ---
    print("\n--- Strategy 4: Sector-Based Pairs Trading (PEP vs KO) ---")
    from sector_pairs_strategy import SectorPairsStrategy
    
    # Fetch additional data for PEP and KO
    sector_tickers = ['PEP', 'KO']
    print(f"Fetching data for {sector_tickers}...")
    sector_data = fetch_data(sector_tickers, start_date, end_date)
    sector_test_data = sector_data.loc['2023-01-01':]
    
    sector_strategy = SectorPairsStrategy(window=50, entry_threshold=2.0, exit_threshold=0.0, use_hedge_ratio=True)
    sector_signals = sector_strategy.generate_signals(sector_test_data)
    sector_portfolio = backtester.run_backtest(sector_test_data, sector_signals)
    
    sector_metrics = calculate_metrics(sector_portfolio)
    print("Sector Pairs Strategy Metrics (Test Period):")
    for k, v in sector_metrics.items():
        print(f"{k}: {v:.4f}")
        
    # 5. Comparison
    print("\nStep 4: Comparing Performance (2023)...")
    plot_performance(
        [arb_portfolio, bb_portfolio, rl_portfolio, sector_portfolio], 
        ['Dual Class Arbitrage', 'Bollinger Bands', 'Reinforcement Learning', 'Sector Pairs (PEP/KO)']
    )
    print("\nDone.")

if __name__ == "__main__":
    main()
