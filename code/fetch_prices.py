import glob, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf
from common import SP500_DIR, PRICES, CACHE


def dataset_tickers():
    f = os.path.join(CACHE, 'tickers.txt')
    if os.path.exists(f):
        return open(f).read().split()
    tk = set()
    for p in sorted(glob.glob(os.path.join(SP500_DIR, '*.parquet'))):
        tk |= set(pq.read_table(p, columns=['ticker']).column('ticker').unique().to_pylist())
    tk = sorted(tk)
    open(f, 'w').write('\n'.join(tk))
    return tk


def main():
    tickers = dataset_tickers()
    todo = [t for t in tickers if not os.path.exists(os.path.join(PRICES, t + '.npz'))]
    print(len(tickers), 'tickers,', len(todo), 'to download')
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        df = None
        for attempt in range(4):
            try:
                df = yf.download(batch, start='2009-06-01', end='2026-04-15', auto_adjust=True,
                                 group_by='ticker', threads=True, progress=False)
                break
            except Exception as e:
                print('retry', e); time.sleep(10)
        if df is None:
            print('batch failed', batch); continue
        for t in batch:
            try:
                d = (df[t] if isinstance(df.columns, pd.MultiIndex) else df).dropna()
            except KeyError:
                print('missing', t); continue
            if len(d) < 300:
                print('short', t, len(d)); continue
            np.savez(os.path.join(PRICES, t + '.npz'), date=d.index.strftime('%Y-%m-%d').values.astype(str),
                     o=d['Open'].values, h=d['High'].values, l=d['Low'].values, c=d['Close'].values,
                     v=d['Volume'].values.astype(float))
        print(i + len(batch), 'done'); time.sleep(1)


if __name__ == '__main__':
    main()
