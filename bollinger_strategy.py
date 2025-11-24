import pandas as pd
import numpy as np

class BollingerBandStrategy:
    def __init__(self, window=20, num_std=2.0):
        """
        Initialize the Bollinger Band strategy.
        
        Args:
            window (int): Lookback window for SMA and Std.
            num_std (float): Number of standard deviations for bands.
        """
        self.window = window
        self.num_std = num_std

    def calculate_bands(self, price):
        """
        Calculates SMA, Upper Band, and Lower Band.
        """
        sma = price.rolling(window=self.window).mean()
        std = price.rolling(window=self.window).std()
        upper_band = sma + (std * self.num_std)
        lower_band = sma - (std * self.num_std)
        return sma, upper_band, lower_band

    def generate_signals(self, data):
        """
        Generates trading signals based on Bollinger Bands.
        
        Args:
            data (pd.DataFrame): DataFrame with asset prices. 
                                 Expects a single column or we take the first one.
        
        Returns:
            pd.DataFrame: DataFrame with 'price', 'sma', 'upper', 'lower', 'position'.
        """
        df = data.copy()
        # If data has multiple columns, take the first one (e.g. GOOG)
        if isinstance(df, pd.DataFrame):
            price = df.iloc[:, 0]
        else:
            price = df
            df = pd.DataFrame(price)
            
        df['price'] = price
        df['sma'], df['upper'], df['lower'] = self.calculate_bands(price)
        
        # Initialize signals
        # Mean Reversion:
        # Buy when price < Lower Band (Oversold)
        # Sell when price > Upper Band (Overbought)
        # Exit when price crosses SMA (Reverted to mean)
        
        df['long_entry'] = df['price'] < df['lower']
        df['short_entry'] = df['price'] > df['upper']
        
        # Exit conditions: Cross SMA
        # We can check if price crosses SMA. 
        # For Long position: Exit if Price >= SMA
        # For Short position: Exit if Price <= SMA
        df['long_exit'] = df['price'] >= df['sma']
        df['short_exit'] = df['price'] <= df['sma']
        
        positions = np.zeros(len(df))
        current_position = 0
        
        for i in range(len(df)):
            if np.isnan(df['sma'].iloc[i]):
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
