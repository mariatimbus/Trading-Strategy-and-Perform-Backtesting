import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def calculate_metrics(portfolio_df):
    """
    Calculates performance metrics.
    
    Args:
        portfolio_df (pd.DataFrame): DataFrame with 'net_return' and 'portfolio_value'.
        
    Returns:
        dict: Dictionary of metrics.
    """
    returns = portfolio_df['net_return']
    
    total_return = (portfolio_df['portfolio_value'].iloc[-1] / portfolio_df['portfolio_value'].iloc[0]) - 1
    
    # Annualized Sharpe Ratio (assuming 252 trading days, risk-free rate = 0)
    if returns.std() == 0:
        sharpe_ratio = 0
    else:
        sharpe_ratio = np.sqrt(252) * (returns.mean() / returns.std())
    
    # Max Drawdown
    cum_returns = (1 + returns).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_drawdown = drawdown.min()
    
    return {
        "Total Return": total_return,
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": max_drawdown
    }

def plot_performance(portfolio_dfs, labels, save_path='performance_comparison.png'):
    """
    Generates performance plots comparing multiple strategies.
    
    Args:
        portfolio_dfs (list): List of portfolio DataFrames.
        labels (list): List of strategy names.
        save_path (str): Path to save the plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Plot 1: Portfolio Value
    for df, label in zip(portfolio_dfs, labels):
        axes[0].plot(df.index, df['portfolio_value'], label=label)
        
    axes[0].set_title('Equity Curve Comparison')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot 2: Drawdown
    for df, label in zip(portfolio_dfs, labels):
        cum_returns = (1 + df['net_return']).cumprod()
        peak = cum_returns.cummax()
        drawdown = (cum_returns - peak) / peak
        axes[1].plot(drawdown.index, drawdown, label=label, alpha=0.7)
        
    axes[1].set_title('Drawdown Comparison')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Performance comparison plot saved to {save_path}")
