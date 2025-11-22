import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from cointegration_search import fetch_data

def run_backtest_segment(tickers, weights, start_date=None, end_date=None,
                         initial_capital=10000, entry_z=1.5, exit_z=0.0,
                         stop_loss_z=100.0, lookback=30, plot=False): # Disabled stop_loss by default

    # 1. SOLVE THE WARMUP PROBLEM
    # Calculate a buffer start date (Lookback * 1.5 days approx to be safe)
    # We need prior data to calculate the moving average for Day 1 of the trade.
    s_date = datetime.strptime(start_date, '%Y-%m-%d')
    buffer_days = int(lookback * 1.5)
    buffer_start_date = (s_date - timedelta(days=buffer_days * 2)).strftime('%Y-%m-%d') # *2 for weekends/holidays safety

    print(f"Fetching data with buffer from {buffer_start_date} to {end_date}...")
    data = fetch_data(tickers, buffer_start_date, end_date)

    if data.empty:
        print("No data.")
        return initial_capital, pd.Series()

    # Calculate Spread
    spread = (data * weights).sum(axis=1)

    # Calculate Z-Score using DYNAMIC Lookback
    window = lookback
    spread_mean = spread.rolling(window=window).mean()
    spread_std = spread.rolling(window=window).std()
    z_score = (spread - spread_mean) / spread_std

    # 2. SLICE DATA TO ACTUAL TRADING PERIOD
    # Now that Z-score is calculated properly for Jan 1, we slice the data
    # to only include the dates the user actually wanted to test.
    mask = (z_score.index >= start_date) & (z_score.index <= end_date)

    # Apply mask to everything
    z_score = z_score.loc[mask]
    data = data.loc[mask]
    spread = spread.loc[mask]

    # Trading Logic
    positions = pd.Series(0, index=z_score.index)

    buy_signals = []
    sell_signals = []
    exit_signals = []
    stop_loss_signals = []

    current_position = 0
    trading_halted = False

    # Loop through the SLICED data (Now starts at index 0 corresponding to Jan 1)
    for i in range(len(z_score)):

        # No need to skip 'window' here anymore because we handled it via buffer
        z = z_score.iloc[i]
        idx = z_score.index[i]

        if trading_halted:
            positions.iloc[i] = 0
            continue

        # STOP LOSS CHECK
        if abs(z) > stop_loss_z:
            if current_position != 0:
                current_position = 0
                exit_signals.append((idx, z))
                stop_loss_signals.append((idx, z))

            trading_halted = True
            positions.iloc[i] = 0
            continue

        # LOGIC: Standard Mean Reversion
        if current_position == 0:
            if z < -entry_z:
                current_position = 1 # Buy Spread
                buy_signals.append((idx, z))
            elif z > entry_z:
                current_position = -1 # Sell Spread
                sell_signals.append((idx, z))
        elif current_position == 1:
            if z > -exit_z: # Reverted to mean from below
                current_position = 0
                exit_signals.append((idx, z))
        elif current_position == -1:
            if z < exit_z: # Reverted to mean from above
                current_position = 0
                exit_signals.append((idx, z))

        positions.iloc[i] = current_position

    # Calculate Returns
    price_changes = data.diff()
    portfolio_change = (price_changes * weights).sum(axis=1)
    basket_value = (data * np.abs(weights)).sum(axis=1)
    daily_returns = portfolio_change / basket_value

    strategy_returns = positions.shift(1) * daily_returns
    equity_curve = initial_capital * (1 + strategy_returns.fillna(0)).cumprod()
    final_capital = equity_curve.iloc[-1] if not equity_curve.empty else initial_capital

    # --- PLOTTING (Same as before) ---
    if plot:
        pct_returns = ((equity_curve - initial_capital) / initial_capital) * 100

        plt.figure(figsize=(12, 8))
        plt.subplot(2, 1, 1)
        plt.plot(z_score, label='Z-Score', color='gray', alpha=0.7)
        plt.axhline(entry_z, color='r', linestyle='--', label='Short Entry')
        plt.axhline(-entry_z, color='g', linestyle='--', label='Long Entry')
        plt.axhline(0, color='black', linewidth=1, label='Mean')

        if buy_signals:
            d, v = zip(*buy_signals)
            plt.scatter(d, v, marker='^', color='g', s=100, zorder=5)
        if sell_signals:
            d, v = zip(*sell_signals)
            plt.scatter(d, v, marker='v', color='r', s=100, zorder=5)
        if exit_signals:
            d, v = zip(*exit_signals)
            plt.scatter(d, v, marker='o', color='b', s=40, zorder=5, label='Exit')
        if stop_loss_signals:
            d, v = zip(*stop_loss_signals)
            plt.scatter(d, v, marker='x', color='black', s=100, zorder=6, label='Stop Loss')

        plt.legend()
        plt.title(f"Z-Score Analysis: {tickers}")

        plt.subplot(2, 1, 2)
        plt.plot(pct_returns, color='blue')
        plt.title("Equity Curve (%)")
        plt.axhline(0, color='black', linewidth=0.5)

        plt.tight_layout()
        plt.show()

    return final_capital, equity_curve

def run_portfolio_backtest(start_date, end_date, initial_capital=10000,
                           entry_z=1.5, exit_z=0.0, lookback=30, plot_signals=False): # Added plot_signals
    """
    Backtest a portfolio of the top 3 pairs with equal capital allocation.
    Loads pairs from top_3_pairs.json and combines their returns.
    """
    import json
    import os

    # Load top pairs (prefer top 10, fallback to top 3)
    if os.path.exists('top_10_pairs.json'):
        filename = 'top_10_pairs.json'
    elif os.path.exists('top_3_pairs.json'):
        filename = 'top_3_pairs.json'
    else:
        print("Error: No top pairs file found (top_10_pairs.json or top_3_pairs.json). Run cointegration_search.py first.")
        return

    with open(filename, 'r') as f:
        top_pairs = json.load(f)

    num_pairs = len(top_pairs)

    # Allocate capital equally
    capital_per_pair = initial_capital / num_pairs

    print("="*80)
    print(f"PORTFOLIO BACKTEST - TOP {num_pairs} PAIRS")
    print("="*80)
    print(f"Period: {start_date} to {end_date}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Capital per Pair: ${capital_per_pair:,.2f}")
    print(f"Number of Pairs: {num_pairs}\n")

    # Run backtest for each pair
    pair_results = []
    equity_curves = []

    for idx, pair_data in enumerate(top_pairs, 1):
        tickers = tuple(pair_data['tickers'])
        weights = np.array(pair_data['weights'])
        sector = pair_data['sector']

        print(f"{'─'*80}")
        print(f"PAIR #{idx}: {tickers} ({sector})")
        print(f"{'─'*80}")

        final_cap, equity_curve = run_backtest_segment(
            tickers, weights,
            start_date=start_date,
            end_date=end_date,
            initial_capital=capital_per_pair,
            entry_z=entry_z,
            exit_z=exit_z,
            lookback=lookback,
            plot=plot_signals # Controlled by parameter
        )

        profit = final_cap - capital_per_pair
        pct_return = (profit / capital_per_pair) * 100

        print(f"Final Capital: ${final_cap:,.2f}")
        print(f"PnL: ${profit:,.2f} ({pct_return:+.2f}%)\n")

        pair_results.append({
            'tickers': tickers,
            'sector': sector,
            'initial': capital_per_pair,
            'final': final_cap,
            'profit': profit,
            'return_pct': pct_return
        })

        equity_curves.append(equity_curve)

    # Combine equity curves
    # Sum all equity curves to get total portfolio value
    portfolio_equity = sum(equity_curves)

    # Calculate portfolio metrics
    total_final = sum([r['final'] for r in pair_results])
    total_profit = total_final - initial_capital
    total_return_pct = (total_profit / initial_capital) * 100

    print("="*80)
    print("PORTFOLIO SUMMARY")
    print("="*80)
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Final Capital: ${total_final:,.2f}")
    print(f"Total PnL: ${total_profit:,.2f}")
    print(f"Total Return: {total_return_pct:+.2f}%\n")

    print("Individual Pair Performance:")
    for idx, result in enumerate(pair_results, 1):
        print(f"  #{idx} {result['tickers']} ({result['sector']}): {result['return_pct']:+.2f}%")

    # Plot combined equity curve
    pct_returns = ((portfolio_equity - initial_capital) / initial_capital) * 100

    plt.figure(figsize=(14, 8))

    # Plot 1: Combined portfolio equity
    plt.subplot(2, 1, 1)
    plt.plot(pct_returns, color='blue', linewidth=2, label='Portfolio')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.title(f"Portfolio Returns - Top {num_pairs} Pairs Combined ({total_return_pct:+.2f}%)")
    plt.ylabel("Return (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Individual pair returns
    plt.subplot(2, 1, 2)
    for idx, (equity_curve, result) in enumerate(zip(equity_curves, pair_results)):
        pair_pct = ((equity_curve - capital_per_pair) / capital_per_pair) * 100
        plt.plot(pair_pct, label=f"{result['tickers']} ({result['return_pct']:+.1f}%)", alpha=0.7)

    plt.axhline(0, color='black', linewidth=0.5)
    plt.title("Individual Pair Returns")
    plt.xlabel("Date")
    plt.ylabel("Return (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return total_final, portfolio_equity

if __name__ == "__main__":
    # Run portfolio backtest with top 3 pairs
    run_portfolio_backtest(
        start_date='2024-01-01',
        end_date='2024-04-01',
        initial_capital=10000,
        entry_z=1.5,
        exit_z=0.0,
        lookback=45,
        plot_signals=True # Enable plotting when running directly
    )