import pandas as pd
import numpy as np

class SectorPairsStrategy:
    def __init__(self, window=20, entry_threshold=2.0, exit_threshold=0.0, use_hedge_ratio=True):
        """
        Initialize the Sector Pairs Trading strategy.
        
        Args:
            window (int): Lookback window for moving average, standard deviation, and hedge ratio.
            entry_threshold (float): Z-score threshold to enter a trade.
            exit_threshold (float): Z-score threshold to exit a trade.
            use_hedge_ratio (bool): Whether to calculate a dynamic hedge ratio (OLS) or use 1.0.
        """
        self.window = window
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.use_hedge_ratio = use_hedge_ratio

    def calculate_hedge_ratio(self, price_a, price_b):
        """
        Calculates the rolling hedge ratio using OLS (Price A = beta * Price B + alpha).
        We only care about beta here.
        """
        if not self.use_hedge_ratio:
            return pd.Series(1.0, index=price_a.index)
            
        # Rolling OLS is expensive in pure pandas/numpy without specialized libs like statsmodels.
        # For simplicity and performance in this example, we'll use a rolling mean of the price ratio
        # as a proxy for the hedge ratio, or we can implement a simple rolling OLS.
        # Let's use the price ratio proxy for simplicity: Ratio = Price A / Price B
        # A better approach is OLS, but let's stick to a robust proxy if we want to avoid heavy loops.
        
        # Actually, let's try to do a rolling covariance/variance calculation for beta if possible.
        # Beta = Cov(A, B) / Var(B)
        
        rolling_cov = price_a.rolling(window=self.window).cov(price_b)
        rolling_var = price_b.rolling(window=self.window).var()
        hedge_ratio = rolling_cov / rolling_var
        
        # Fill NaNs
        hedge_ratio = hedge_ratio.ffill().bfill()
        return hedge_ratio

    def calculate_spread(self, price_a, price_b):
        """
        Calculates the spread: Spread = Price A - (Hedge Ratio * Price B)
        """
        hedge_ratio = self.calculate_hedge_ratio(price_a, price_b)
        spread = price_a - (hedge_ratio * price_b)
        return spread, hedge_ratio

    def calculate_zscore(self, spread):
        """
        Calculates the Z-score of the spread based on a rolling window.
        """
        mean_spread = spread.rolling(window=self.window).mean()
        std_spread = spread.rolling(window=self.window).std()
        zscore = (spread - mean_spread) / std_spread
        return zscore

    def generate_signals(self, data):
        """
        Generates trading signals based on Z-score of the sector pair spread.
        
        Args:
            data (pd.DataFrame): DataFrame with columns corresponding to the two assets.
                                 Assumes column 0 is Asset A and column 1 is Asset B.
        
        Returns:
            pd.DataFrame: DataFrame with 'spread', 'zscore', 'long_entry', 'short_entry', etc.
        """
        df = data.copy()
        asset_a = df.iloc[:, 0]
        asset_b = df.iloc[:, 1]
        
        spread, hedge_ratio = self.calculate_spread(asset_a, asset_b)
        df['spread'] = spread
        df['hedge_ratio'] = hedge_ratio
        df['zscore'] = self.calculate_zscore(df['spread'])
        
        # Initialize signals
        # Long Spread: Buy A, Sell B (when spread is too low)
        # Short Spread: Sell A, Buy B (when spread is too high)
        
        df['long_entry'] = df['zscore'] < -self.entry_threshold
        df['short_entry'] = df['zscore'] > self.entry_threshold
        
        df['long_exit'] = df['zscore'] >= -self.exit_threshold
        df['short_exit'] = df['zscore'] <= self.exit_threshold
        
        positions = np.zeros(len(df))
        current_position = 0
        
        for i in range(len(df)):
            if np.isnan(df['zscore'].iloc[i]):
                continue
                
            if current_position == 0:
                if df['long_entry'].iloc[i]:
                    current_position = 1
                elif df['short_entry'].iloc[i]:
                    current_position = -1
            elif current_position == 1:
                if df['long_exit'].iloc[i]:
                    current_position = 0
            elif current_position == -1:
                if df['short_exit'].iloc[i]:
                    current_position = 0
            
            positions[i] = current_position
            
        df['position'] = positions
        return df
