# Gold 30-Second Candle Trading Strategy Backtester

This project implements two classic algorithmic trading strategies using **high-frequency gold price data (30-second candles)**:

1. **RSI Strategy (Relative Strength Index)**
2. **Moving Average (MA) Crossover Strategy**

The script loads historical data, computes indicators, generates signals, runs a backtest, evaluates performance, and plots the results.

---

## 🔗 Kaggle Notebook

A version of this project is also available on Kaggle:

https://www.kaggle.com/code/chocosof/gold-30-sec-candles

---

## 📌 Project Overview

High-frequency datasets (like 30-sec candles) are noisy but very useful for testing short-term trading strategies such as scalping and momentum trading.  

This project simulates:

### **1. RSI Oversold/Overbought Strategy**
- Compute RSI(14)
- Buy when RSI < 30  
- Sell when RSI > 70  
- Simple momentum reversal rule

### **2. Moving Average Crossover Strategy**
- Compute a moving average (e.g., MA200)
- Detect price crossing the MA:
  - Price crosses **above → BUY**
  - Price crosses **below → SELL**

Each strategy is backtested on real price data over several years.

---

## 📂 Project Structure

gold-backtester/  
├─ data/
│  └─ XAUUSD_30sec.csv
├─ figures/
│  ├─ equity_curves.png
│  └─ ma_rsi_plots.png
├─ src/
│  └─ Gold_30-sec_candles
├─ README.md
└─ requirements.txt

---

## 📈 Features

- Loads and processes 30-second candle data  
- Computes RSI(14)  
- Computes Moving Average (MA-N)  
- Implements:
  - RSI oversold/overbought strategy  
  - Price–MA crossover strategy  
- Backtesting engine:
  - Trades 1 unit per signal  
  - Includes transaction fees  
  - No short selling  
- Performance metrics:
  - Total Return  
  - CAGR  
  - Volatility  
  - Sharpe Ratio  
  - Max Drawdown  
- Visualizations:
  - Equity curves for all strategies  
  - Price + MA  
  - RSI with thresholds  

