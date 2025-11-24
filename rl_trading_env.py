import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class TradingEnv(gym.Env):
    """
    Custom Trading Environment that follows gymnasium interface.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df, initial_balance=100000, commission=0.0005):
        super(TradingEnv, self).__init__()
        
        self.df = df.copy()
        self.initial_balance = initial_balance
        self.commission = commission
        
        # Pre-calculate indicators
        self._calculate_indicators()
        
        # Action space: 0=Hold, 1=Long, 2=Short
        self.action_space = spaces.Discrete(3)
        
        # Observation space: 
        # [Log Return, Volatility, Position, RSI, MACD, SMA_Ratio, ATR]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32)
        
        self.reset()

    def _calculate_indicators(self):
        # Handle column access
        if 'Adj Close' in self.df.columns:
            price = self.df['Adj Close']
        else:
            price = self.df.iloc[:, 0]
            
        # 1. RSI (14)
        delta = price.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.df['rsi'] = 100 - (100 / (1 + rs))
        self.df['rsi'] = self.df['rsi'].fillna(50) # Fill NaN with neutral
        
        # 2. MACD (12, 26, 9)
        exp1 = price.ewm(span=12, adjust=False).mean()
        exp2 = price.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        self.df['macd'] = macd - signal # Histogram
        self.df['macd'] = self.df['macd'].fillna(0)
        
        # 3. SMA Ratio (Price / SMA 20)
        sma = price.rolling(window=20).mean()
        self.df['sma_ratio'] = price / sma
        self.df['sma_ratio'] = self.df['sma_ratio'].fillna(1.0)
        
        # 4. ATR (14) - Approximation using High-Low if available, else just use Volatility proxy
        # Since we might only have Close, let's use rolling std of returns as a volatility proxy (ATR-like)
        # Or if we have High/Low we can do real ATR. Let's assume we might only have Close from yfinance 'Adj Close' series.
        # We'll stick to Rolling Std of returns as "Volatility" but we already have that in _next_observation.
        # Let's add Rolling Std here as a column to be faster.
        self.df['volatility'] = price.pct_change().rolling(window=20).std().fillna(0)
        
        # 5. Log Return
        self.df['log_return'] = np.log(price / price.shift(1)).fillna(0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 30 # Start after windows
        self.balance = self.initial_balance
        self.position = 0 # 0=Flat, 1=Long, -1=Short
        self.shares = 0
        self.portfolio_value = self.initial_balance
        self.trades = []
        
        return self._next_observation(), {}

    def _next_observation(self):
        # Get window of data
        # Features:
        # 1. Log Return
        # 2. Volatility
        # 3. Position
        # 4. RSI
        # 5. MACD
        # 6. SMA Ratio
        # 7. ATR (Volatility) - Duplicate? Let's use the pre-calculated one.
        
        # We defined shape=(7,)
        
        obs = np.array([
            self.df['log_return'].iloc[self.current_step],
            self.df['volatility'].iloc[self.current_step],
            self.position,
            self.df['rsi'].iloc[self.current_step] / 100.0, # Normalize
            self.df['macd'].iloc[self.current_step],
            self.df['sma_ratio'].iloc[self.current_step],
            self.df['volatility'].iloc[self.current_step] # Using volatility as 7th feature for now
        ], dtype=np.float32)
        
        return obs

    def step(self, action):
        # Execute action
        # 0 = Hold
        # 1 = Long (Buy)
        # 2 = Short (Sell)
        
        # Handle column access
        if 'Adj Close' in self.df.columns:
            price_col = 'Adj Close'
        else:
            price_col = self.df.columns[0]
            
        current_price = self.df[price_col].iloc[self.current_step]
        
        # Map action to position change
        # We want to go to target position.
        # Action 0 (Hold): Keep current position? Or Go Flat?
        # Usually Discrete actions in trading: 0=Hold, 1=Buy, 2=Sell is ambiguous.
        # Let's define:
        # 0: Go Flat / Stay Flat
        # 1: Go Long
        # 2: Go Short
        
        target_position = 0
        if action == 1:
            target_position = 1
        elif action == 2:
            target_position = -1
        else:
            target_position = 0
            
        # Calculate transaction cost
        # If position changes
        cost = 0
        if target_position != self.position:
            # Turnover calculation
            # 0 -> 1: 100%
            # 1 -> -1: 200%
            # -1 -> 1: 200%
            # 1 -> 0: 100%
            turnover = abs(target_position - self.position)
            cost = turnover * self.commission * self.portfolio_value
            
        self.position = target_position
        
        # Move to next step
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        
        # Calculate Reward
        # Reward = Change in Portfolio Value
        # New Portfolio Value = Old Value * (1 + Strategy Return) - Cost
        
        next_price = self.df[price_col].iloc[self.current_step]
        price_return = (next_price - current_price) / current_price
        
        strategy_return = self.position * price_return
        
        new_portfolio_value = self.portfolio_value * (1 + strategy_return) - cost
        reward = new_portfolio_value - self.portfolio_value
        
        self.portfolio_value = new_portfolio_value
        
        obs = self._next_observation()
        info = {'portfolio_value': self.portfolio_value}
        
        return obs, reward, terminated, truncated, info

    def render(self, mode='human'):
        print(f'Step: {self.current_step}, Value: {self.portfolio_value}')
