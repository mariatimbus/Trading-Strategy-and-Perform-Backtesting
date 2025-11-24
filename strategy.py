import pandas as pd
import numpy as np

class DualClassArbitrage:
    def __init__(self, window=20, entry_threshold=2.0, exit_threshold=0.0):
        """
        Initialize the Dual Class Arbitrage strategy.
        
        Args:
            window (int): Lookback window for moving average and standard deviation.
            entry_threshold (float): Z-score threshold to enter a trade.
            exit_threshold (float): Z-score threshold to exit a trade.
        """
        self.window = window
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def calculate_spread(self, price_a, price_b):
        """
        Calculates the price spread (Price A - Price B).
        Assumes Price A is the 'expensive' one usually, or just the first one.
        For GOOG vs GOOGL, they trade very close, but we track the difference.
        """
        return price_a - price_b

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
        Generates trading signals based on Z-score.
        
        Args:
            data (pd.DataFrame): DataFrame with columns corresponding to the two assets.
                                 Assumes column 0 is Asset A (Long/Short) and column 1 is Asset B (Short/Long).
        
        Returns:
            pd.DataFrame: DataFrame with 'spread', 'zscore', 'long_signal', 'short_signal'.
        """
        df = data.copy()
        asset_a = df.iloc[:, 0]
        asset_b = df.iloc[:, 1]
        
        df['spread'] = self.calculate_spread(asset_a, asset_b)
        df['zscore'] = self.calculate_zscore(df['spread'])
        
        # Initialize signals
        df['long_entry'] = df['zscore'] < -self.entry_threshold
        df['short_entry'] = df['zscore'] > self.entry_threshold
        
        df['long_exit'] = df['zscore'] >= -self.exit_threshold
        df['short_exit'] = df['zscore'] <= self.exit_threshold
        
        # We need to maintain positions. 
        # 1 = Long Spread (Buy A, Sell B)
        # -1 = Short Spread (Sell A, Buy B)
        # 0 = Flat
        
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
