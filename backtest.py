import pandas as pd
import numpy as np

class Backtester:
    def __init__(self, initial_capital=100000.0, transaction_cost_pct=0.001):
        """
        Initialize the Backtester.
        
        Args:
            initial_capital (float): Starting portfolio value.
            transaction_cost_pct (float): Transaction cost per trade (e.g., 0.001 for 0.1%).
        """
        self.initial_capital = initial_capital
        self.transaction_cost_pct = transaction_cost_pct

    def run_backtest(self, data, signals):
        """
        Simulates the strategy performance.
        
        Args:
            data (pd.DataFrame): DataFrame with asset prices.
            signals (pd.DataFrame): DataFrame with 'position' column from Strategy.
            
        Returns:
            pd.DataFrame: DataFrame with portfolio value and daily returns.
        """
        df = signals.copy()
        
        # Check if we are doing spread trading (2 assets) or single asset
        if isinstance(data, pd.Series):
            is_spread_strategy = False
        else:
            is_spread_strategy = data.shape[1] >= 2 and 'spread' in signals.columns
        
        if is_spread_strategy:
            # Asset prices
            price_a = data.iloc[:, 0]
            price_b = data.iloc[:, 1]
            
            # Calculate daily returns of the assets
            ret_a = price_a.pct_change().fillna(0)
            ret_b = price_b.pct_change().fillna(0)
            
            df['position_delayed'] = df['position'].shift(1).fillna(0)
            
            # Strategy Returns (Spread)
            df['strategy_return'] = 0.5 * df['position_delayed'] * (ret_a - ret_b)
            
            # Transaction Costs (Spread)
            # Cost logic from before
            df['position_change'] = df['position'].diff().abs().fillna(0)
            # Spread trade involves 2 legs, so cost is higher? 
            # Previous logic: 0->1 (100% turnover), 1->-1 (200% turnover).
            # We kept it as position_change * cost_pct.
            # Let's stick to that for consistency.
            df['transaction_costs'] = df['position_change'] * self.transaction_cost_pct
            
        else:
            # Single Asset Strategy
            # Assume data is the price series or take the first column
            if isinstance(data, pd.DataFrame):
                price = data.iloc[:, 0]
            else:
                price = data
                
            ret = price.pct_change().fillna(0)
            
            df['position_delayed'] = df['position'].shift(1).fillna(0)
            
            # Strategy Returns (Directional)
            # Position 1 = Long 100%
            # Position -1 = Short 100%
            df['strategy_return'] = df['position_delayed'] * ret
            
            # Transaction Costs
            df['position_change'] = df['position'].diff().abs().fillna(0)
            df['transaction_costs'] = df['position_change'] * self.transaction_cost_pct

        df['net_return'] = df['strategy_return'] - df['transaction_costs']
        
        # Calculate Portfolio Value
        df['portfolio_value'] = self.initial_capital * (1 + df['net_return']).cumprod()
        
        return df
