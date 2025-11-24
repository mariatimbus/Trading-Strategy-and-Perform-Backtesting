import pandas as pd
from stable_baselines3 import PPO
from rl_trading_env import TradingEnv
import numpy as np

def train_agent(data, total_timesteps=10000):
    """
    Trains a PPO agent on the given data.
    
    Args:
        data (pd.DataFrame): Training data.
        total_timesteps (int): Number of steps to train.
        
    Returns:
        model: Trained PPO model.
    """
    env = TradingEnv(data)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    return model

def predict_agent(model, data):
    """
    Runs the trained model on data to generate signals.
    
    Args:
        model: Trained PPO model.
        data (pd.DataFrame): Data to predict on.
        
    Returns:
        pd.DataFrame: DataFrame with 'position' column.
    """
    env = TradingEnv(data)
    obs, _ = env.reset()
    
    positions = np.zeros(len(data))
    # Fill initial positions with 0 (before step 20)
    
    # We need to iterate through the environment to get observations correctly
    # The env starts at step 20.
    
    # Actually, we can just loop through the env until done.
    
    done = False
    step_idx = env.current_step
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # env.step updates current_step.
        # The action taken at step_idx results in position at step_idx (conceptually for next day return)
        # In our env, we set self.position = target_position immediately.
        # And return is calculated based on that position * next price return.
        
        # We need to record the position for the backtester.
        # The backtester expects 'position' column.
        
        # env.position is the position held during the step.
        positions[step_idx] = env.position
        
        step_idx += 1
        done = terminated or truncated
        
    df = data.copy()
    df['position'] = positions
    return df
