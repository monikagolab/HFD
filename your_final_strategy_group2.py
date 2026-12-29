# SAMPLE CODE - final strategy for GROUP 2 (AUD, CAD, XAU, XAG)
# Quantitative strategies on High Frequency Data, 2026/2027
#
# Strategy (EXAMPLE ONLY - replace it with your own):
#   momentum based on two intersecting exponential moving averages
#   (fast: EMA20, slow: EMA80 - 5-minute data), applied to gold (XAU) only

# we load the necessary libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# in-sample quarters (folder "data/")
quarters = ['2024_Q1', '2024_Q3', '2024_Q4',
            '2025_Q2', '2025_Q4',
            '2026_Q1', '2026_Q2']

# !!! in the FINAL REPORT add the out-of-sample quarters (folder "data_oos/"):
# quarters = ['2024_Q1', '2024_Q2', '2024_Q3', '2024_Q4',
#             '2025_Q1', '2025_Q2', '2025_Q3', '2025_Q4',
#             '2026_Q1', '2026_Q2', '2026_Q3', '2026_Q4']

# contract specification
point_value = 100      # XAU: 100 USD per 1 USD change of the gold price
cost_bp = 1            # transaction cost: 1 basis point of the contract value
                       # (price * point value) per one-way transaction


# annualized Sharpe ratio (x - daily PnL)
def mySR(x, scale=252):
    return np.sqrt(scale) * np.nanmean(x) / np.nanstd(x, ddof=1)


# annualized Calmar ratio in monetary terms (x - daily PnL):
# annualized average daily PnL / |maximum drawdown of the cumulative PnL|
def myCR(x, scale=252):
    cum_pnl = x.cumsum()
    max_dd = (cum_pnl - cum_pnl.cummax()).min()   # <= 0
    if max_dd == 0:
        return np.nan                              # no drawdown at all
    return scale * x.mean() / abs(max_dd)


# summary statistic for a quarter (see the assessment rules):
#   stat = (netSR - 0.5) * log(1 + |net PnL| / 1000)
# minimum activity: at least 60 trades in the quarter,
# otherwise stat = -5
def summary_stat(net_SR, net_PnL, n_trades):
    if n_trades < 60:
        return -5.0
    return (net_SR - 0.5) * np.log1p(np.abs(net_PnL) / 1000)


# file of a given quarter - in-sample ("data/") or out-of-sample
# ("data_oos/") folder; returns the file name and the sample
def data_file(group, quarter):
    for folder, sample in [('data', 'in-sample'), ('data_oos', 'out-of-sample')]:
        f = os.path.join(folder, f'{group}_{quarter}.parquet')
        if os.path.exists(f):
            return f, sample
    raise FileNotFoundError(f'{group}_{quarter}.parquet not found in data/ or data_oos/')


# create an empty list to store summaries for all quarters
summary_list = []

for quarter in quarters:

    file_, sample = data_file('data2', quarter)
    data2 = pd.read_parquet(file_)

    # let's set the datetime index
    data2.set_index('datetime', inplace=True)

    # "pos_flat" = 1 if position has to be flat (= 0) - we do not trade
    pos_flat = np.zeros(len(data2))

    # do not hold positions during the break (exit all positions
    # 10 minutes before the break starts, i.e. at 16:50) and
    # do not trade within the first 10 minutes after the break (until 18:10)
    times = data2.index.time
    pos_flat[(times >= pd.to_datetime("16:50").time()) &
             (times <= pd.to_datetime("18:10").time())] = 1

    # apply the strategy
    ##############################################################

    # exponential moving averages
    # (missing values during the breaks are skipped, so the averages
    # continue after the break)
    fastEMA = data2["XAU"].ewm(span=20).mean()
    slowEMA = data2["XAU"].ewm(span=80).mean()

    # insert NaNs wherever the original price is missing
    fastEMA[data2["XAU"].isna()] = np.nan
    slowEMA[data2["XAU"].isna()] = np.nan

    # position for the momentum strategy - decided based on
    # information from the PREVIOUS minute (shift(1))
    cond_long = fastEMA.shift(1) > slowEMA.shift(1)
    nonmiss = fastEMA.shift(1).notna() & slowEMA.shift(1).notna()

    # if any of the values is missing, we cannot make a position decision
    pos = np.where(nonmiss, np.where(cond_long, 1, -1), np.nan)
    pos[pos_flat == 1] = 0
    pos = pd.Series(pos, index=data2.index)

    # gross PnL in USD
    pnl_gross = (pos * data2["XAU"].diff() * point_value).fillna(0)

    # number of transactions (a switch from -1 to +1 counts as 2)
    ntrans = pos.diff().abs().fillna(0)

    # net PnL in USD
    # cost of one transaction = 0.00015 * price(t-1) * point value
    # (the transaction is executed at the price of the previous minute/bar)
    cost = (cost_bp / 10000) * data2["XAU"].shift(1) * point_value
    pnl_net = pnl_gross - (ntrans * cost).fillna(0)

    # aggregate to daily data
    # !!! a trading day lasts from 18:00 to 17:00 of the next calendar day,
    # so we shift the time by 6 hours before taking the date
    # (Sunday evening is added to Monday)
    day = (data2.index + pd.Timedelta(hours=6)).date
    pnl_gross_d = pnl_gross.groupby(day).sum()
    pnl_net_d = pnl_net.groupby(day).sum()
    ntrans_d = ntrans.groupby(day).sum()

    # performance measures
    # if there are no transactions (or no variation of daily PnL)
    # in the quarter, the SR is set to 0
    no_trades = (ntrans_d.sum() == 0)
    gross_SR = 0 if (no_trades or pnl_gross_d.std() == 0) else mySR(pnl_gross_d)
    net_SR = 0 if (no_trades or pnl_net_d.std() == 0) else mySR(pnl_net_d)
    gross_PnL = pnl_gross_d.sum()
    net_PnL = pnl_net_d.sum()
    gross_CR = myCR(pnl_gross_d)
    net_CR = myCR(pnl_net_d)
    av_daily_ntrans = ntrans_d.mean()

    n_trades = ntrans_d.sum()      # total number of trades in the quarter
    stat = summary_stat(net_SR, net_PnL, n_trades)

    # collect the results
    summary_list.append({'quarter': quarter,
                         'sample': sample,
                         'gross_SR': gross_SR,
                         'net_SR': net_SR,
                         'gross_PnL': gross_PnL,
                         'net_PnL': net_PnL,
                         'gross_CR': gross_CR,
                         'net_CR': net_CR,
                         'av_daily_ntrans': av_daily_ntrans,
                         'n_trades': n_trades,
                         'stat': stat})

    # plot of cumulative gross and net PnL (daily data)
    # and save it as a png file
    dates = pd.to_datetime(pnl_gross_d.index)
    plt.figure(figsize=(12, 6))
    plt.plot(dates, pnl_gross_d.cumsum(), label='Gross PnL', color='blue')
    plt.plot(dates, pnl_net_d.cumsum(), label='Net PnL', color='red')
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title('Cumulative Gross and Net PnL (' + quarter + ')')
    plt.ylabel('USD')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"data2_{quarter}.png", dpi=300, bbox_inches="tight")
    plt.close()

# summary for all quarters (+ the sum of the summary statistic)
summary_data2_all_quarters = pd.DataFrame(summary_list)
print(summary_data2_all_quarters.round(2))

# final score: sum of stat, out-of-sample quarters with the weight of 2
weights = np.where(summary_data2_all_quarters['sample'] == 'out-of-sample', 2, 1)
print("weighted sum of stat:",
      round((weights * summary_data2_all_quarters['stat']).sum(), 2))

# save the summary for all quarters to a csv file
summary_data2_all_quarters.to_csv('summary_data2_all_quarters.csv', index=False)
