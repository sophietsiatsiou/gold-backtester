# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

"""
GOLD 30-seconds candles

This script:
1. Loads 30-second gold candlestick data from CSV.
2. Computes technical indicators: RSI and Moving Average (MA).
3. Generates trading signals based on:
   - RSI oversold/overbought thresholds
   - Price / MA crossover.
4. Runs a simple backtest with these signals.
5. Evaluates performance (returns, Sharpe, drawdown).
6. Plots the equity curves and indicators.
"""

#################################################################################
####################### Data of gold, 30-seconds candles #######################
# 30-seconds candles -> 30 seconds of trading for any assets for price movement ("candle") during a fixed time period
# They are high-frequency intraday data (30-seconds).
    # Advantages:
# Very detailed view of price movement
# Allows you to test short-term trading strategies (e.g., scalping)
    # Disadvantages:
# Data size becomes large
# More noise
# Backtests can be slower
# Strategies need to account for transaction fees & slippage
#################################################################################

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
# Printing the full path for all folders and files inside '/kaggle/input'
# for dirname, _, filenames in os.walk('/kaggle/input'): # _ is for subfolders
#    for filename in filenames:
#        print(os.path.join(dirname, filename))

# Files are located in "/kaggle/input/<dataset-name>/name" #

# ============================================================
# 0. Basic assumptions about the data
#
# We assume the CSV has columns:
#   Timestamp, Open, High, Low, Close
#
# Each row is a 30-second "candle":
#   - Timestamp = the time associated with that 30s interval
#   - Open      = price at the start of the 30s interval
#   - High      = highest price during those 30 seconds
#   - Low       = lowest price during those 30 seconds
#   - Close     = price at the end of the 30s interval
#
# Example row you showed:
#   2003-05-05 03:01:00  340.551  340.912  340.551  340.707
#
# This means:
#   From 03:01:00 to (roughly) 03:01:30,
#   price opened at 340.551, at some point went up to 340.912,
#   down to 340.551 at worst, and ended (closed) at 340.707.
#
# There may be gaps in Timestamp if there were no trades recorded
# or if the data provider didn't provide every single 30-second bar.
# That's okay for our backtest.
# ============================================================

#################################################################################
# ===============================================================================
# 1. Loading the data

def load_gold_data(path: str) -> pd.DataFrame:
    """
    Load gold 30-second candles from a CSV file.

    Parameters
    ----------
    path : str
        File path to the CSV (e.g. "gold_30s.csv").

    Returns
    -------
    Table : pd.DataFrame
        DataFrame indexed by Timestamp with at least one column:
        'Close' containing the closing price per 30-second candle.
    """

    Table = pd.read_csv(path)

    # Exploration of the data
    # print(Table.head())
    # Table.tail()
    # Table.shape
    # Table.info()
    # Table.describe()

    # Indentify missing values and detecting duplicates, If they exist, decide how to handle them
    # Table.isnull().sum()
    # Table.duplicated().sum()

    # Convert 'Timestamp' as time/datetime (for sorting, slicing by dates, resampling, etc.)
    Table['Timestamp'] = pd.to_datetime(Table['Timestamp'])

    # Set Timestamp as the index and sort, so we have a clean time series
    Table = Table.set_index('Timestamp').sort_index()

    # Keep only the closing value, as RSI and MA using only the closing price
    Table = Table[['Close']]

    return Table
# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 2. Compute some technical Indicators (RSI -> relative strength index and MA -> moving average)
# Indicators transform raw price data into something that (hopefully) reveals patterns, momentum or trends

def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI).

    RSI measures momentum by comparing the magnitude of recent gains
    to recent losses. It outputs values between 0 and 100.
    * RSI high (e.g. >70): market considered overbought (price went up a lot recently).
    * RSI low (e.g. <30): market considered oversold (price went down a lot recently).

    Parameters
    ----------
    prices : pd.Series
        Series of prices (e.g. Close), indexed by time.
    period : int
        Lookback period for RSI (typical default is 14).

    Returns
    -------
    rsi : pd.Series
        RSI values corresponding to each price point.
    """
    # Price changes between consecutive candles
    # So, delta = price_t - price_{t-1}
    delta = prices.diff()

    # Separate positive (gains) and negative (losses) changes
    gain = delta.clip(lower=0)        # positive changes, else 0
    loss = -delta.clip(upper=0)       # negative changes, else 0

    # Average gains and losses over the window (simple moving average version) (e.g. 14 periods)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Compute Relative Strength (RS)
    # Where, RS = average gain / average loss
    rs = avg_gain / avg_loss.replace(0, np.nan)

    # Compute RSI from RS
    rsi = 100 - (100 / (1 + rs))

    return rsi

# MA_t = average of the last N closes
    # For example, window = 200, which on 30-second data is about 100 minutes (200 * 30 seconds).
# Why a moving average?
    # - It smooths out short-term noise and reveals the underlying trend.
    # - If price is above the MA → uptrend.
    # - If price is below the MA → downtrend.

def compute_ma(prices: pd.Series, window: int) -> pd.Series:
    """
    Compute a simple moving average (MA).

    Parameters
    ----------
    prices : pd.Series
        Series of prices (e.g. Close), indexed by time.
    window : int
        Number of candles over which to average.

    Returns
    -------
    ma : pd.Series
        Moving average of the prices.
    """
    return prices.rolling(window=window, min_periods=window).mean()
# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 3. Trading signals (turning indicators into actions)

# Rules:
    # - If RSI < 30 → buy (signal +1), expecting a bounce from oversold.
    # - If RSI > 70 → sell (signal -1), expecting a pullback from overbought.
    # - Otherwise → no trade (0).

def rsi_strategy_signals(rsi: pd.Series,
                         low_threshold: float = 30,
                         high_threshold: float = 70) -> pd.Series:
    """
    Generate trading signals based on RSI.

    Rules (classic example):
    - If RSI < low_threshold  (oversold)   -> buy signal (+1)
    - If RSI > high_threshold (overbought) -> sell signal (-1)
    - Otherwise                            -> no action (0)

    Parameters
    ----------
    rsi : pd.Series
        RSI time series.
    low_threshold : float
        RSI level below which we consider price oversold.
    high_threshold : float
        RSI level above which we consider price overbought.

    Returns
    -------
    signals : pd.Series
        Time series of signals {+1, 0, -1}.
    """
    signals = pd.Series(0, index=rsi.index)  # default: no action

    signals[rsi < low_threshold] = 1   # buy
    signals[rsi > high_threshold] = -1 # sell

    return signals

# We look for the moments when price crosses the MA:
    # - If price goes from below MA to above MA → buy (+1).
    # - If price goes from above MA to below MA → sell (-1).
# We detect crosses by comparing the sign of (price - MA) now vs previous bar:
    # - Cross up: prev_diff < 0 and current_diff >= 0.
    # - Cross down: prev_diff > 0 and current_diff <= 0.

def ma_crossover_signals(prices: pd.Series,
                         ma: pd.Series) -> pd.Series:
    """
    Generate trading signals when price crosses a moving average.

    Rules:
    - If price crosses from BELOW MA to ABOVE MA -> buy signal (+1)
    - If price crosses from ABOVE MA to BELOW MA -> sell signal (-1)
    - Otherwise                                  -> no action (0)

    We detect a cross by looking at the sign of (price - MA)
    at time t and t-1.

    Parameters
    ----------
    prices : pd.Series
        Price series (e.g. Close).
    ma : pd.Series
        Moving average of the price.

    Returns
    -------
    signals : pd.Series
        Time series of signals {+1, 0, -1}.
    """
    # Start with "no action" everywhere
    signals = pd.Series(0, index=prices.index)

    # Difference between price and MA
    diff = prices - ma
    prev_diff = diff.shift(1)

    # Cross from below to above: (previous diff < 0, current diff >= 0)
    buy_mask = (prev_diff < 0) & (diff >= 0)
    signals[buy_mask] = 1

    # Cross from above to below: (previous diff > 0, current diff <= 0)
    sell_mask = (prev_diff > 0) & (diff <= 0)
    signals[sell_mask] = -1

    return signals
# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 4. Backtesting engine

# We have:
    # - Price series (prices)
    # - Signal series (signals)
# We want to simulate what happens if we follow the signals with real money.
# State we track:
    # - cash: how much money we have.
    # - position: how many units of gold we hold.
    # - equity: total portfolio value = cash + position * price.

def backtest(prices: pd.Series,
             signals: pd.Series,
             starting_cash: float = 10_000.0,
             fee_rate: float = 0.0005) -> pd.Series:
    """
    Run a simple backtest, trading 1 unit per signal.

    Assumptions:
    - We always trade 1 unit when we receive a signal.
    - +1 signal -> buy 1 unit (if enough cash).
    - -1 signal -> sell 1 unit (if we hold at least 1 unit).
    - No short selling (we never go below 0 units held).
    - Each trade incurs a proportional fee (fee_rate * trade_value).

    Parameters
    ----------
    prices : pd.Series
        Price series (e.g. Close).
    signals : pd.Series
        Time series of trade signals {+1, 0, -1}.
    starting_cash : float
        Initial amount of cash.
    fee_rate : float
        Proportional transaction cost (0.0005 = 0.05%).

    Returns
    -------
    equity : pd.Series
        Time series of total portfolio value (cash + position * price).
    """
    # Align prices and signals on timestamps (drop anything unmatched)
    # Ensure both series have exactly the same timestamps.
    # Avoid executing a signal at a time with no price or vice versa.
    prices, signals = prices.align(signals, join='inner')

    cash = starting_cash
    position = 0.0  # number of units held (e.g. ounces or contracts of gold)
    equity_list = []

    # Iterate chronologically through all time steps
    for timestamp, price in prices.items():
        signal = signals.loc[timestamp]

        # Fees: Real markets charge transaction costs.
        # With high-frequency (30-second) strategies, many trades happen; ignoring fees would be unrealistically optimistic.

        # BUY 1 unit if signal is +1
        if signal == 1:
            cost = price
            fee = cost * fee_rate
            # Only buy if we have enough cash to cover cost + fee
            if cash >= cost + fee:
                cash -= (cost + fee)
                position += 1.0

        # SELL 1 unit if signal is -1
        elif signal == -1:
            # Only sell if we actually hold at least 1 unit (no short selling)
            if position >= 1.0:
                revenue = price
                fee = revenue * fee_rate
                cash += (revenue - fee)
                position -= 1.0

        # Calculate portfolio equity at this time step
        equity = cash + position * price
        equity_list.append((timestamp, equity))

    # Convert the list of (timestamp, equity) into a Series
    equity = pd.Series(
        [e for (_, e) in equity_list],
        index=[t for (t, _) in equity_list],
        name="Equity"
    )

    return equity
# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 5. Performance evaluation

def performance_stats(equity: pd.Series) -> dict:
    """
    Compute basic performance statistics from an equity curve.

    Metrics:
    - total_return   : final / initial - 1
    - CAGR           : annualized Compound Annual Growth Rate
    - volatility     : annualized standard deviation of returns
    - Sharpe         : CAGR / volatility (simplified, risk-free rate = 0)
    - max_drawdown   : worst peak-to-trough drop (negative number)

    NOTE: We approximate an "annual" number of bars based on 30-second data:
    - 30 seconds = 2 bars per minute
    - 2 * 60 = 120 bars per hour
    - 120 * 24 = 2880 bars per day
    - 2880 * 252 trading days ≈ 725,760 bars per year

    Parameters
    ----------
    equity : pd.Series
        Time series of portfolio equity.

    Returns
    -------
    stats : dict
        Dictionary with performance metrics.
    """
    equity = equity.dropna()

    # Compute simple returns between time steps
    # Needed for volatility and Sharpe.
    returns = equity.pct_change().dropna()

    if len(returns) == 0:
        # Avoid crashing on extremely short series
        return {
            "total_return": np.nan,
            "CAGR": np.nan,
            "volatility": np.nan,
            "Sharpe": np.nan,
            "max_drawdown": np.nan
        }

    # Total return
    # What fraction of the initial capital did we gain or lose?
    total_return = equity.iloc[-1] / equity.iloc[0] - 1

    # Annualization factor (approximate) for 30-second candles
    bars_per_day = 24 * 60 * 2        # 2880
    bars_per_year = bars_per_day * 252

    # CAGR (assuming compounding over the number of bars)
    # CAGR: annualized growth rate if returns compounded to the same result
    cagr = (1 + total_return) ** (bars_per_year / len(returns)) - 1

    # Annualized volatility
    # Volatility: risk measure (how much returns fluctuate)
    vol = returns.std() * np.sqrt(bars_per_year)

    # Simplified Sharpe ratio
    # Sharpe: return per unit of risk (simplified: no risk-free rate)
    sharpe = cagr / vol if vol != 0 else np.nan

    # Max drawdown: worst relative drop from a previous peak (peak-to-trough)
    # Very important for understanding risk and how painful the strategy can be
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()

    return {
        "total_return": total_return,
        "CAGR": cagr,
        "volatility": vol,
        "Sharpe": sharpe,
        "max_drawdown": max_dd
    }
# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 6. Main script

if __name__ == "__main__":

    # Data [function 1]
    data = load_gold_data('/kaggle/input/xauusd-30sec/XAUUSD_30sec.csv')
    prices = data['Close']

    # Indicators [function 2]
    data['RSI_14'] = compute_rsi(prices, period=14)
    data['MA_200'] = compute_ma(prices, window=200)  # 200 * 30s ~ 100 minutes

    # Generate trading signals [function 3]
    rsi_signals = rsi_strategy_signals(
        data['RSI_14'],
        low_threshold=30,
        high_threshold=70
    )

    ma_signals = ma_crossover_signals(
        prices,
        data['MA_200']
    )

    # Run backtests [function 4]
    equity_rsi = backtest(prices, rsi_signals, starting_cash=10_000)
    # equity_rsi.name = "RSI_30_70"

    equity_ma = backtest(prices, ma_signals, starting_cash=10_000)
    # equity_ma.name = "MA_200_crossover"

    # Buy & hold benchmark (for comparison)
    first_price = prices.iloc[0]
    units_bh = 10_000 / first_price # how many units of gold you can buy with 10,000 at that first price
    equity_bh = units_bh * prices # at any later time, the value of your holdings = (number of units) × (current price)
    # equity_bh.name = "Buy_and_Hold"

    # Print performance stats [function 5]
    print("=== PERFORMANCE STATS ===")
    print("RSI strategy:", performance_stats(equity_rsi))
    print("MA strategy :", performance_stats(equity_ma))
    print("Buy & Hold  :", performance_stats(equity_bh))

    # Plot equity curves
    plt.figure(figsize=(12, 6))
    equity_rsi.plot(label='RSI 30/70')
    equity_ma.plot(label='MA 200 crossover')
    equity_bh.plot(label='Buy & Hold')
    plt.title('Equity Curves – Gold 30-second candles')
    plt.xlabel('Time')
    plt.ylabel('Equity (starting at 10,000)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Plot price + MA and RSI
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(prices, label='Gold Close')
    ax1.plot(data['MA_200'], label='MA 200')
    ax1.set_ylabel('Price')
    ax1.legend()

    ax2.plot(data['RSI_14'], label='RSI 14')
    ax2.axhline(30, linestyle='--', label='RSI 30')
    ax2.axhline(70, linestyle='--', label='RSI 70')
    ax2.set_ylabel('RSI')
    ax2.set_xlabel('Time')
    ax2.legend()

    plt.tight_layout()
    plt.show()
# ===============================================================================
#################################################################################
