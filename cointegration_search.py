import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import matplotlib.pyplot as plt
import itertools
from datetime import datetime, timedelta
import json

def fetch_data(tickers, start_date, end_date):
    """
    Fetches historical adjusted close prices for the given tickers.
    """
    print(f"Fetching data for {len(tickers)} tickers from {start_date} to {end_date}...")
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

    # Handle yfinance data structure changes
    # Depending on yfinance version, 'Close' might be at the top level or second level
    try:
        data = data['Close']
    except KeyError:
        pass # If data is already just Close prices or structured differently

    # Drop columns with all NaNs (tickers that failed to download)
    data = data.dropna(axis=1, how='all')
    # Fill forward missing values
    data = data.ffill()
    return data

def perform_johansen_test(df, det_order=0, k_ar_diff=1):
    """
    Performs the Johansen cointegration test on the dataframe.
    Returns the test statistics and critical values.
    """
    # The Johansen test requires at least 12 observations
    if len(df) < 12:
        return None

    # det_order: -1 (no constant/trend), 0 (constant), 1 (constant+trend)
    # k_ar_diff: Number of lags in the difference (p-1 where p is lag order of VAR)
    try:
        result = coint_johansen(df, det_order, k_ar_diff)
        return result
    except Exception as e:
        print(f"Error running Johansen test: {e}")
        return None

def find_best_basket(tickers, start_date=None, end_date=None, basket_size=2, data=None, verbose=True):
    """
    Searches for the best cointegrating basket of a given size.
    Can provide either (tickers, start_date, end_date) OR (tickers, data).
    """
    if data is None:
        if start_date is None or end_date is None:
            raise ValueError("Must provide either data or start_date and end_date")
        data = fetch_data(tickers, start_date, end_date)
    else:
        # Ensure we only use the tickers present in the provided data
        valid_tickers = [t for t in tickers if t in data.columns]
        if len(valid_tickers) < len(tickers) and verbose:
            print(f"Warning: Only {len(valid_tickers)} of {len(tickers)} tickers found in provided data.")
        data = data[valid_tickers]

    if data.empty:
        if verbose: print("No data available.")
        return None, None

    # Ensure unique columns
    data = data.loc[:, ~data.columns.duplicated()]

    best_basket = None
    best_trace_stat_ratio = 0 # Higher is better (stat / critical_value)

    if verbose: print("Calculating correlation matrix...")
    corr_matrix = data.corr()

    # Get pairs with correlation > 0.6
    high_corr_pairs = []
    tickers_list = data.columns.tolist()

    for i in range(len(tickers_list)):
        for j in range(i + 1, len(tickers_list)):
            t1 = tickers_list[i]
            t2 = tickers_list[j]
            if abs(corr_matrix.loc[t1, t2]) > 0.6: # Threshold 0.6
                high_corr_pairs.append((t1, t2))

    combinations = high_corr_pairs
    if verbose: print(f"Testing {len(combinations)} combinations (filtered from {len(tickers_list)*(len(tickers_list)-1)//2})...")

    for combo in combinations:
        df_subset = data[list(combo)].dropna()
        result = perform_johansen_test(df_subset)

        if result is None:
            continue

        trace_stat = result.lr1[0]
        crit_val_95 = result.cvt[0, 1] # 95% confidence

        if trace_stat > crit_val_95:
            ratio = trace_stat / crit_val_95
            if ratio > best_trace_stat_ratio:
                best_trace_stat_ratio = ratio
                best_basket = {
                    'tickers': combo,
                    'eigenvectors': result.evec[:, 0], # First eigenvector corresponds to largest eigenvalue
                    'trace_stat': trace_stat,
                    'crit_val_95': crit_val_95
                }

    return best_basket, data

def calculate_half_life(spread):
    """
    Calculate the half-life of mean reversion for a spread using OLS regression.
    Half-life = -ln(2) / lambda, where lambda is the mean reversion speed.
    """
    spread_lag = spread.shift(1)
    spread_diff = spread - spread_lag

    spread_lag = spread_lag.dropna()
    spread_diff = spread_diff.dropna()

    common_index = spread_lag.index.intersection(spread_diff.index)
    spread_lag = spread_lag.loc[common_index]
    spread_diff = spread_diff.loc[common_index]

    X = spread_lag.values
    y = spread_diff.values

    lambda_param, _ = np.polyfit(X, y, 1)

    if lambda_param < 0:
        half_life = -np.log(2) / lambda_param
        return half_life
    else:
        return None

def plot_spread(basket, data, rank=None):
    """
    Plots the spread of the cointegrated basket.
    Added 'rank' parameter for display purposes.
    """
    if not basket:
        print("No cointegrating basket found.")
        return

    tickers = basket['tickers']
    weights = basket['eigenvectors']

    df_subset = data[list(tickers)]

    # Calculate spread: w1*P1 + w2*P2 + ...
    spread = (df_subset * weights).sum(axis=1)

    plt.figure(figsize=(12, 6))
    plt.plot(spread, label='Spread')
    plt.axhline(spread.mean(), color='red', linestyle='--', label='Mean')

    title_text = f"Cointegration Spread: {', '.join(tickers)}"
    if rank:
        title_text = f"Rank #{rank} - {title_text}"

    plt.title(title_text)
    plt.legend()
    plt.grid(True)
    plt.show()


# Universe organized by sectors
SECTORS = {
    'Technology': ['AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'META', 'NVDA', 'AMD', 'INTC', 'CRM', 'ADBE', 'ORCL', 'IBM', 'CSCO', 'QCOM', 'TXN', 'AVGO', 'ACN', 'NOW', 'ANET', 'CDNS', 'SNPS', 'ADSK', 'PANW', 'FTNT', 'CRWD', 'ZS', 'NET', 'OKTA', 'SNOW'],
    'Financials': ['JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'AXP', 'V', 'MA', 'BLK', 'BX', 'SCHW', 'PGR', 'CB', 'MMC', 'AON', 'AJG', 'ICE', 'CME', 'SPGI', 'MCO', 'MSCI', 'COF', 'CFG', 'KEY', 'USB', 'TFC', 'MTB', 'RF'],
    'Healthcare': ['UNH', 'JNJ', 'LLY', 'PFE', 'MRK', 'ABBV', 'TMO', 'DHR', 'BMY', 'AMGN', 'GILD', 'CVS', 'CI', 'ELV', 'HUM', 'REGN', 'VRTX', 'ISRG', 'IDXX', 'DXCM', 'ILMN', 'BIIB', 'MRNA', 'BSX', 'MDT', 'SYK', 'EW', 'GEHC', 'HCA', 'PODD'],
    'Consumer_Discretionary': ['TSLA', 'HD', 'LOW', 'MCD', 'SBUX', 'NKE', 'TGT', 'BKNG', 'TJX', 'CMG', 'ORLY', 'AZO', 'ROST', 'ULTA', 'DG', 'DLTR', 'YUM', 'DPZ', 'F', 'GM', 'ABNB', 'UBER', 'LVS', 'MGM', 'CCL', 'RCL', 'NCLH', 'MAR'],
    'Consumer_Staples': ['WMT', 'PG', 'KO', 'PEP', 'COST', 'PM', 'MO', 'CL', 'KMB', 'EL', 'GIS', 'SYY', 'MDLZ', 'MNST', 'KHC', 'HSY', 'K', 'CAG', 'CPB', 'SJM', 'TAP', 'KDP', 'KVUE'],
    'Energy': ['XOM', 'CVX', 'COP', 'SLB', 'EOG', 'MPC', 'PSX', 'VLO', 'OXY', 'KMI', 'WMB', 'HAL', 'DVN', 'FANG', 'OKE', 'TRGP', 'CTRA'],
    'Industrials': ['BA', 'CAT', 'UNP', 'HON', 'UPS', 'GE', 'LMT', 'RTX', 'DE', 'MMM', 'ETN', 'ITW', 'EMR', 'CARR', 'PCAR', 'NSC', 'CSX', 'FDX', 'ODFL', 'JBHT', 'GD', 'NOC', 'LHX', 'TDG', 'AXON'],
    'Utilities': ['NEE', 'DUK', 'SO', 'AEP', 'D', 'SRE', 'PEG', 'ED', 'EXC', 'XEL', 'WEC', 'ES', 'ETR', 'FE', 'ATO', 'CMS', 'NI', 'EVRG', 'CNP', 'PPL', 'PNW', 'NRG', 'CEG'],
    'Materials': ['LIN', 'APD', 'SHW', 'FCX', 'NEM', 'DOW', 'ECL', 'DD', 'NUE', 'MLM', 'VMC', 'EMN', 'CF', 'MOS', 'ALB', 'BALL'],
    'Real_Estate': ['PLD', 'AMT', 'CCI', 'SPG', 'PSA', 'EQIX', 'DLR', 'O', 'WELL', 'AVB', 'EQR', 'VICI', 'INVH', 'MAA', 'ESS', 'VTR', 'ARE', 'BXP'],
    'Communications': ['DIS', 'CMCSA', 'T', 'VZ', 'NFLX', 'TMUS', 'CHTR', 'EA', 'TTWO', 'FOXA', 'FOX', 'MTCH', 'NWSA', 'NWS', 'OMC', 'IPG'],
    'ETFs': ['SPY', 'QQQ', 'DIA', 'IWM', 'GLD', 'SLV', 'TLT', 'HYG', 'LQD', 'EEM', 'EFA', 'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE']
}

def find_top_pairs(start_date, end_date, n=10, verbose=False):
    """
    Searches all sectors for the best cointegrating pairs and returns the top n overall.
    """
    if verbose:
        print("=" * 80)
        print(f"SECTOR-BASED COINTEGRATION SEARCH ({start_date} to {end_date})")
        print("=" * 80)

    sector_results = {}

    for sector_name, tickers in SECTORS.items():
        if verbose:
            print(f"\n{'='*80}")
            print(f"Searching {sector_name} sector ({len(tickers)} tickers)...")
            print(f"{'='*80}")

        best_basket, data = find_best_basket(tickers, start_date, end_date, basket_size=2, verbose=False)

        if best_basket:
            ticker_pair = best_basket['tickers']
            weights = best_basket['eigenvectors']
            df_subset = data[list(ticker_pair)]
            spread = (df_subset * weights).sum(axis=1)
            half_life = calculate_half_life(spread)

            sector_results[sector_name] = {
                'basket': best_basket,
                'half_life': half_life,
                'data': data
            }

            if verbose:
                print(f"✓ Best Pair: {ticker_pair}")
                print(f"  Trace Stat: {best_basket['trace_stat']:.2f}")
                print(f"  Half-Life: {half_life:.2f} days" if half_life else "  Half-Life: N/A (no mean reversion)")
        else:
            if verbose:
                print(f"✗ No cointegrating pair found in {sector_name}")

    if verbose:
        print(f"\n{'='*80}")
        print(f"TOP {n} PAIRS ACROSS ALL SECTORS")
        print(f"{'='*80}")

    all_pairs = []
    for sector_name, result in sector_results.items():
        basket = result['basket']
        half_life = result['half_life']
        trace_ratio = basket['trace_stat'] / basket['crit_val_95']

        all_pairs.append({
            'sector': sector_name,
            'tickers': basket['tickers'],
            'weights': basket['eigenvectors'],
            'trace_stat': basket['trace_stat'],
            'crit_val_95': basket['crit_val_95'],
            'trace_ratio': trace_ratio,
            'half_life': half_life,
            'data': result['data']
        })

    # Sort by trace ratio (descending)
    all_pairs.sort(key=lambda x: x['trace_ratio'], reverse=True)

    # Get top n
    top_pairs = all_pairs[:n]
    return top_pairs

if __name__ == "__main__":
    # Training period
    start_date = '2023-01-01'
    end_date = '2024-01-01'

    n_pairs = 3
    top_pairs = find_top_pairs(start_date, end_date, n=n_pairs, verbose=True)

    if top_pairs:
        for rank, pair_info in enumerate(top_pairs, 1):
            print(f"\n{'─'*80}")
            print(f"RANK #{rank}")
            print(f"{'─'*80}")
            print(f"Sector: {pair_info['sector']}")
            print(f"Tickers: {pair_info['tickers']}")
            print(f"Trace Stat: {pair_info['trace_stat']:.4f}")
            print(f"Critical Value (95%): {pair_info['crit_val_95']:.4f}")
            print(f"Trace Ratio: {pair_info['trace_ratio']:.2f}x")
            print(f"Eigenvectors (Weights): {pair_info['weights']}")
            if pair_info['half_life']:
                print(f"Half-Life: {pair_info['half_life']:.2f} days")

        # Save top n to JSON
        top_data = []
        for pair_info in top_pairs:
            top_data.append({
                'sector': pair_info['sector'],
                'tickers': list(pair_info['tickers']),
                'weights': pair_info['weights'].tolist(),
                'trace_stat': pair_info['trace_stat'],
                'crit_val_95': pair_info['crit_val_95'],
                'trace_ratio': pair_info['trace_ratio'],
                'half_life': pair_info['half_life'] if pair_info['half_life'] else None
            })

        filename = f'top_{n_pairs}_pairs.json'
        with open(filename, 'w') as f:
            json.dump(top_data, f, indent=4)

        print(f"\n✓ Saved top {n_pairs} pairs to '{filename}'")

        # Plot spreads for Top Pairs (limit to top 10 for plotting if n is huge, but here n=10 is fine)
        print(f"\n{'='*80}")
        print(f"PLOTTING TOP {len(top_pairs)} PAIRS")
        print(f"{'='*80}")

        # Create a figure with subplots
        num_plots = len(top_pairs)
        fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots))
        if num_plots == 1:
            axes = [axes]

        for i, pair_info in enumerate(top_pairs):
            rank = i + 1
            print(f"Plotting Rank #{rank}: {pair_info['tickers']}")

            ax = axes[i]
            tickers = pair_info['tickers']
            weights = pair_info['weights']
            data = pair_info['data']

            df_subset = data[list(tickers)]
            spread = (df_subset * weights).sum(axis=1)

            ax.plot(spread, label='Spread')
            ax.axhline(spread.mean(), color='red', linestyle='--', label='Mean')

            title_text = f"Rank #{rank} - {pair_info['sector']}: {', '.join(tickers)}"
            if pair_info['half_life']:
                title_text += f" (Half-Life: {pair_info['half_life']:.1f}d)"

            ax.set_title(title_text)
            ax.legend(loc='upper right')
            ax.grid(True)

        plt.tight_layout()
        plt.show()

    else:
        print("\n✗ No cointegrating pairs found in any sector")