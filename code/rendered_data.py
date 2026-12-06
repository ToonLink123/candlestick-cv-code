import glob, os
import numpy as np
import pandas as pd
import torch
from common import PRICES, CACHE, HORIZON, split_of, class6
from render import render_chart, moving_average, rolling_std
from patterns import detect

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VARIANTS = {
    'C': (False, False),
    'CV': (True, False),
    'CVI': (True, True),
}


def load_prices():
    f = os.path.join(CACHE, 'prices_all.npz')
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    cols = {k: [] for k in ['o', 'h', 'l', 'c', 'v', 'ma5', 'ma20', 'ma60', 'ma120', 'sd20', 'date', 'tick', 'pos']}
    tickers = []
    for ti, p in enumerate(sorted(glob.glob(os.path.join(PRICES, '*.npz')))):
        z = np.load(p, allow_pickle=True)
        c = z['c'].astype(float)
        ok = np.isfinite(c) & (c > 0) & np.isfinite(z['o']) & np.isfinite(z['h']) & np.isfinite(z['l'])
        tickers.append(os.path.basename(p)[:-4])
        for k in 'ohlcv':
            cols[k].append(z[k].astype(float)[ok])
        c = c[ok]
        cols['ma5'].append(moving_average(c, 5)); cols['ma20'].append(moving_average(c, 20))
        cols['ma60'].append(moving_average(c, 60)); cols['ma120'].append(moving_average(c, 120))
        cols['sd20'].append(rolling_std(c, 20))
        cols['date'].append(z['date'][ok]); cols['tick'].append(np.full(ok.sum(), ti)); cols['pos'].append(np.arange(ok.sum()))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out['tickers'] = np.array(tickers)
    np.savez(f, **out)
    return out


def build_samples():
    f = os.path.join(CACHE, 'render_samples.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    P = load_prices()
    rows = []
    for ti, t in enumerate(P['tickers']):
        g = np.where(P['tick'] == ti)[0]
        o, h, l, c = P['o'][g], P['h'][g], P['l'][g], P['c'][g]
        pat = detect(o, h, l, c)
        n = len(g)
        e = np.arange(125, n - HORIZON)
        pct = (c[e + HORIZON] / c[e] - 1) * 100
        rows.append(pd.DataFrame({'g': g[e], 'ticker': t, 'end_date': P['date'][g[e]], 'pct_return': pct,
                                  'pattern': pat[e]}))
    s = pd.concat(rows, ignore_index=True)
    s['label6'] = class6(s['pct_return'].values)
    s['up'] = (s['pct_return'] > 0).astype(int)
    s['split'] = split_of(s['end_date'].values)
    s.to_parquet(f)
    return s


class RenderedCharts(torch.utils.data.Dataset):
    def __init__(self, samples, variant='CV', window=20, target='up', size=224):
        self.g = samples['g'].values
        self.y = samples[target].values.astype(np.int64)
        self.idx = samples.index.values
        self.vol, self.ind = VARIANTS[variant]
        self.W, self.size = window, size
        self.P = None

    def __len__(self):
        return len(self.g)

    def raw(self, i):
        if self.P is None:
            self.P = load_prices()
        P, e = self.P, self.g[i]
        s = slice(e - self.W + 1, e + 1)
        ma = bb = None
        if self.ind:
            ma = {5: P['ma5'][s], 60: P['ma60'][s], 120: P['ma120'][s]}
            bb = (P['ma20'][s] + 2 * P['sd20'][s], P['ma20'][s] - 2 * P['sd20'][s])
        return render_chart(P['o'][s], P['h'][s], P['l'][s], P['c'][s], P['v'][s], size=self.size,
                            volume=self.vol, ma=ma, bb=bb)

    def __getitem__(self, i):
        x = (self.raw(i).astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), self.y[i], self.idx[i]


def matched_samples():
    f = os.path.join(CACHE, 'matched_samples.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    from sp500_data import load_meta
    s = build_samples()
    m = load_meta()[['ticker', 'end_date', 'pct_return', 'label6', 'up', 'split']].reset_index().rename(
        columns={'index': 'sp_idx', 'pct_return': 'ds_pct', 'label6': 'ds_label6', 'up': 'ds_up', 'split': 'ds_split'})
    j = s.merge(m, on=['ticker', 'end_date'], how='inner')
    j.to_parquet(f)
    return j


if __name__ == '__main__':
    s = build_samples()
    print(len(s), s.split.value_counts().to_dict())
    print(s.pattern.value_counts().sort_index().to_dict())
    j = matched_samples()
    print('matched', len(j), 'label agreement up:', (j.up == j.ds_up).mean(), 'corr pct:', np.corrcoef(j.pct_return, j.ds_pct)[0, 1])
    print(j.ds_split.value_counts().to_dict())
