# Pairs Trading Using Johansen Test: Trace Ratios and Eigenvectors

This repository contains a backtesting framework for pairs trading using the Johansen test, specifically focusing on trace ratios and eigenvectors to identify and trade cointegrated pairs.

# Contributers

- Hansel Chen
- Ian Liu

# Key Features

- Johansen Test for cointegration
- Trace Ratios for pair selection
- Eigenvectors for optimal portfolio weights
- OLS Regression for calculating Half-Life
- Rolling backtesting framework
- Sector filtering
- Dynamic entry/exit based on z-scores
- Lookback period for mean reversion
- Capital allocation per pair
- Portfolio equity curve visualization

# Installation

```bash
pip install -r requirements.txt
```
# Usage (run each file in this order)

cointegration_search.py:
Finds the best 3 cointegration pairs for a given time period with a 1 year lookback period. Graphs the trace ratio and eigenvectors for each pair. Also runs OLS Regression for calculating Half-Life.

pairs_trading_backtest.py:
Runs a backtest for a given pair of stocks using the Johansen test, trace ratio, and eigenvectors to identify and trade cointegrated pairs. The results include:

- Graph of buy, sell, and exit signals
- Z score bands
- Portfolio equity curve
- Individual pair profits

rolling_backtest.py:
Runs a rolling backtest for 2024, re-optimizing every 3 months and trading the top 3 pairs for the next 3 months. The results include:

- Initial capital
- Final capital
- Total return
- Cumulative pair profits
- Portfolio equity curve

Notes:
- The backtesting framework is a simulation and does not account for transaction costs and slippage.
- All the parameters such as date, z-scores, and lookback periods are adjustable, so feel free to experiment with different values.
- The universe dataset is a limited basket of stocks of around 100 stocks and ETFs seperated by catagory, so the results may not be representative of the entire market. If you wish to use a different universe, you can modify the universe dataset in the cointegration_search.py file, but make sure to sort them by industry sector.




