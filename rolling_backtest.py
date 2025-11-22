import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from cointegration_search import find_top_pairs
from pairs_trading_backtest import run_backtest_segment

def run_rolling_backtest_2024():
    """
    Rolling backtest for 2024:
    - Re-optimize every 3 months (find top 10 pairs)
    - Trade top 10 pairs for the next 3 months
    - Repeat 4 times (Q1, Q2, Q3, Q4)
    """

    # Define quarters for 2024
    quarters = [
        {
            'train_start': '2023-01-01', 'train_end': '2024-01-01',
            'trade_start': '2024-01-01', 'trade_end': '2024-04-01',
            'name': 'Q1 2024'
        },
        {
            'train_start': '2023-04-01', 'train_end': '2024-04-01',
            'trade_start': '2024-04-01', 'trade_end': '2024-07-01',
            'name': 'Q2 2024'
        },
        {
            'train_start': '2023-07-01', 'train_end': '2024-07-01',
            'trade_start': '2024-07-01', 'trade_end': '2024-10-01',
            'name': 'Q3 2024'
        },
        {
            'train_start': '2023-10-01', 'train_end': '2024-10-01',
            'trade_start': '2024-10-01', 'trade_end': '2024-12-31',
            'name': 'Q4 2024'
        }
    ]

    initial_capital = 10000
    current_capital = initial_capital
    portfolio_equity_curve = pd.Series(dtype=float)

    print("=" * 80)
    print("ROLLING BACKTEST 2024 - TOP 3 PAIRS STRATEGY")
    print("=" * 80)
    print(f"Initial Capital: ${initial_capital:,.2f}\n")

    for quarter in quarters:
        print(f"\n{'='*80}")
        print(f"{quarter['name']}")
        print(f"{'='*80}")
        print(f"Training: {quarter['train_start']} to {quarter['train_end']}")
        print(f"Trading:  {quarter['trade_start']} to {quarter['trade_end']}")

        # 1. Find Top 3 Pairs
        print("\nFinding top 3 cointegrating pairs...")
        top_pairs = find_top_pairs(quarter['train_start'], quarter['train_end'], n=3, verbose=False)

        if not top_pairs:
            print("✗ No pairs found. Holding cash.")
            continue

        print(f"\nTop {len(top_pairs)} Pairs for {quarter['name']}:")
        for i, p in enumerate(top_pairs, 1):
            print(f"  #{i}: {p['tickers']} ({p['sector']}) - Trace Ratio: {p['trace_ratio']:.2f}x")

        # 2. Trade Portfolio
        capital_per_pair = current_capital / len(top_pairs)
        quarter_equity_curves = []
        pair_profits = []

        print(f"\nTrading with ${current_capital:,.2f} total (${capital_per_pair:,.2f} per pair)...")

        for pair_info in top_pairs:
            tickers = tuple(pair_info['tickers'])
            weights = np.array(pair_info['weights'])

            final_cap, equity_curve = run_backtest_segment(
                tickers, weights,
                start_date=quarter['trade_start'],
                end_date=quarter['trade_end'],
                initial_capital=capital_per_pair,
                entry_z=1.5,
                exit_z=0.0,
                lookback=45,
                plot=False
            )

            profit = final_cap - capital_per_pair
            pair_profits.append({
                'tickers': tickers,
                'profit': profit,
                'return': (profit / capital_per_pair) * 100
            })

            quarter_equity_curves.append(equity_curve)

        # Combine equity curves for the quarter
        # Align indices just in case
        if quarter_equity_curves:
            combined_equity = sum(quarter_equity_curves)

            # Calculate quarter performance
            quarter_start_val = combined_equity.iloc[0]
            quarter_end_val = combined_equity.iloc[-1]
            quarter_profit = quarter_end_val - quarter_start_val
            quarter_return = (quarter_profit / quarter_start_val) * 100

            print(f"\nQuarter Result: ${quarter_profit:,.2f} ({quarter_return:+.2f}%)")
            print("Individual Pairs:")
            for p in pair_profits:
                print(f"  {p['tickers']}: ${p['profit']:,.2f} ({p['return']:+.2f}%)")

            # Update capital
            current_capital = quarter_end_val

            # Append to total equity curve
            portfolio_equity_curve = pd.concat([portfolio_equity_curve, combined_equity])

    # Final Results
    print(f"\n{'='*80}")
    print("FINAL RESULTS 2024")
    print(f"{'='*80}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Final Capital:   ${current_capital:,.2f}")
    total_return = ((current_capital - initial_capital) / initial_capital) * 100
    print(f"Total Return:    {total_return:+.2f}%")

    # Plot
    if not portfolio_equity_curve.empty:
        pct_returns = ((portfolio_equity_curve - initial_capital) / initial_capital) * 100

        plt.figure(figsize=(12, 6))
        plt.plot(pct_returns, label='Portfolio (Top 3 Pairs)', color='blue', linewidth=2)
        plt.axhline(0, color='black', linewidth=0.5)
        plt.title("Rolling Backtest 2024 - Top 3 Pairs Strategy")
        plt.ylabel("Return (%)")
        plt.xlabel("Date")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    run_rolling_backtest_2024()
