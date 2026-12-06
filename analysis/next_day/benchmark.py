import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, early_stopping
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prices import HERE, ROOT, SEED, load, symbols
from rescore import score
sys.path.insert(0, str(ROOT / 'code'))
from models import resnet18
from patterns import BEARISH, BULLISH, PATTERNS, detect
from render import render_chart

WINDOW, SIZE, BATCH, EPOCHS = 20, 112, 128, 3
CAP = 30000
SIGN = np.array([1.0 if p in BULLISH else 0.0 if p in BEARISH else np.nan for p in PATTERNS])
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build():
    calendar = load('SPY', '2009-01-01').close.dropna().index
    next_date = pd.Series(calendar, index=calendar).shift(-1)
    frames, prices, missing = [], [], []
    requested = symbols()[1]
    for ticker in requested:
        try:
            df = load(ticker, '2009-01-01').reindex(calendar)
        except FileNotFoundError:
            missing.append(ticker)
            continue
        c = df.close
        df['ma5'] = c.rolling(5).mean()
        df['ma60'] = c.rolling(60).mean()
        df['ma120'] = c.rolling(120).mean()
        mid, width = c.rolling(20).mean(), 2 * c.rolling(20).std()
        df['upper'], df['lower'] = mid + width, mid - width
        valid = df.notna().all(axis=1) & (df[['open', 'high', 'low', 'close']] > 0).all(axis=1) & (df.volume >= 0)
        valid &= (df.high >= df[['open', 'close']].max(axis=1)) & (df.low <= df[['open', 'close']].min(axis=1))
        valid = (valid.rolling(WINDOW).sum() == WINDOW) & (c.shift(-1) > 0)
        split = np.full(len(df), 'omit', object)
        for name, lo, hi in [('train', '2010-01-01', '2021-06-30'), ('val', '2021-07-01', '2022-12-20'),
                             ('test', '2023-01-01', '2026-03-06')]:
            split[(calendar >= lo) & (next_date <= hi)] = name
        ix = np.flatnonzero(valid & (split != 'omit'))
        bars = df.to_numpy(dtype=np.float64)
        rules = detect(*(bars[:, k] for k in range(4)))
        frames.append(pd.DataFrame({'ticker': ticker, 'stock': len(prices), 'end': ix, 'end_date': calendar[ix],
                                    'target_date': next_date.iloc[ix].values, 'split': split[ix], 'pattern': rules[ix],
                                    'next_up': (c.values[ix+1] > c.values[ix]).astype(int),
                                    'r1_pct': 100 * (c.values[ix+1] / c.values[ix] - 1)}))
        prices.append(bars)
    all_rows = pd.concat(frames, ignore_index=True)
    train = all_rows[all_rows.split == 'train']
    train = train.sample(min(CAP, len(train)), random_state=SEED).sort_index()
    rows = pd.concat([train, all_rows[all_rows.split == 'val'], all_rows[all_rows.split == 'test']], ignore_index=True)
    assert not rows.duplicated(['ticker', 'end_date']).any()
    assert (rows.end_date < rows.target_date).all()
    assert rows[rows.split == 'train'].target_date.max() < rows[rows.split == 'val'].end_date.min()
    assert rows[rows.split == 'val'].target_date.max() < rows[rows.split == 'test'].end_date.min()
    return prices, rows, missing


def window(prices, stock, end):
    return prices[stock][end - WINDOW + 1:end + 1].T


def images(prices, rows, variant, size=SIZE):
    out = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    for i, (s, e) in enumerate(zip(rows.stock, rows.end)):
        o, h, l, c, v, ma5, ma60, ma120, hi, lo = window(prices, s, e)
        out[i] = render_chart(o, h, l, c, v, size=size, volume=variant != 'C',
                              ma={5: ma5, 60: ma60, 120: ma120} if variant == 'CVI' else None,
                              bb=(hi, lo) if variant == 'CVI' else None)
    return out


def numeric(prices, rows, indexes):
    x = np.empty((len(rows), 10 * WINDOW), np.float32)
    for i, (s, e) in enumerate(zip(rows.stock, rows.end)):
        w = window(prices, s, e)
        vals = w / w[3, -1] - 1
        vals[4] = np.log((w[4] + 1) / (w[4].mean() + 1))
        x[i] = vals.ravel()
    tr, va, te = indexes
    y = rows.next_up.to_numpy()
    lr = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear', C=0.1, max_iter=400, random_state=SEED))
    lr.fit(x[tr], y[tr])
    tree = LGBMClassifier(n_estimators=250, num_leaves=15, min_child_samples=250, learning_rate=0.03, metric='auc',
                          reg_lambda=1, random_state=SEED, n_jobs=4, verbosity=-1)
    tree.fit(x[tr], y[tr], eval_set=[(x[va], y[va])], callbacks=[early_stopping(30, first_metric_only=True, verbose=False)])
    return {'logistic': lr.predict_proba(x[te])[:, 1], 'lightgbm': tree.predict_proba(x[te])[:, 1]}, int(tree.best_iteration_)


def tensor_batch(rgb):
    x = torch.from_numpy(rgb).to(DEVICE).permute(0, 3, 1, 2).float().div_(255)
    return (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]


@torch.no_grad()
def infer(model, rgb, indices):
    model.eval()
    parts = []
    for start in range(0, len(indices), BATCH):
        x = tensor_batch(rgb[indices[start:start + BATCH]])
        with torch.cuda.amp.autocast(enabled=DEVICE.type == 'cuda'):
            logits = model(x)
        parts.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(parts)


def fit_cnn(prices, rows, indexes, variant):
    tr, va, te = indexes
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    rgb, y = images(prices, rows, variant), rows.next_up.to_numpy()
    model = resnet18(2, pretrained=True).to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    batches = (len(tr) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=EPOCHS*batches, pct_start=.05)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == 'cuda')
    best, checkpoint, history = -1., None, []
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for start in range(0, len(order), BATCH):
            i = order[start:start+BATCH]
            x = tensor_batch(rgb[i])
            with torch.cuda.amp.autocast(enabled=DEVICE.type == 'cuda'):
                loss = torch.nn.functional.cross_entropy(model(x), torch.from_numpy(y[i]).long().to(DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
        auc = roc_auc_score(y[va], infer(model, rgb, va)[:, 1])
        history.append(float(auc))
        if auc > best:
            best, checkpoint = auc, copy.deepcopy(model.state_dict())
        print(variant, 'epoch', epoch + 1, 'validation AUC', round(auc, 4), flush=True)
    model.load_state_dict(checkpoint)
    return infer(model, rgb, te)[:, 1], history


def pattern_calls(prices, test):
    model = resnet18(len(PATTERNS), pretrained=False)
    weights = ROOT / 'models/pattern_cnn_resnet18.pt'
    model.load_state_dict(torch.load(str(weights), map_location='cpu', weights_only=True))
    model = model.to(DEVICE, memory_format=torch.channels_last)
    calls = []
    for start in range(0, len(test), BATCH):
        rows = test.iloc[start:start+BATCH]
        rgb = images(prices, rows, 'CV', size=224)
        calls.extend(SIGN[infer(model, rgb, np.arange(len(rows))).argmax(1)])
    return np.asarray(calls)


def paired_interval(results, name, baseline):
    pred = results[name].to_numpy() > .5
    ref = results[baseline].to_numpy() > .5
    y = results.next_up.to_numpy()
    daily = pd.DataFrame({'diff': (pred == y).astype(int) - (ref == y).astype(int), 'n': 1}).groupby(results.end_date.to_numpy()).sum()
    n = len(daily)
    rng = np.random.RandomState(SEED)
    starts = rng.randint(n, size=(2000, (n+19)//20))
    blocks = ((starts[:, :, None] + np.arange(20)) % n).reshape(2000, -1)[:, :n]
    boot = daily['diff'].values[blocks].sum(1) / daily.n.values[blocks].sum(1)
    return {'difference_pp': float(100 * daily['diff'].sum()/daily.n.sum()),
            '95pct_block_interval_pp': (100 * np.quantile(boot, [.025, .975])).tolist()}


def main():
    torch.set_num_threads(4)
    prices, rows, missing = build()
    indexes = [np.flatnonzero(rows.split == k) for k in ['train', 'val', 'test']]
    test = rows.iloc[indexes[2]].reset_index(drop=True)
    print('device:', DEVICE, 'train/val/test:', [len(i) for i in indexes], 'stocks:', test.ticker.nunique(), flush=True)
    scores, best_iteration = numeric(prices, rows, indexes)
    histories = {}
    for variant in ['C', 'CVI']:
        scores['resnet18_'+variant], histories[variant] = fit_cnn(prices, rows, indexes, variant)
    scores['always_up'] = np.ones(len(test))
    scores['last_candle_green'] = np.array([prices[s][e, 3] > prices[s][e, 0] for s,e in zip(test.stock, test.end)], dtype=float)
    scores['rule_patterns'] = SIGN[test.pattern.values]
    scores['image_patterns'] = pattern_calls(prices, test)
    result_rows = test[['ticker', 'end_date', 'target_date', 'r1_pct', 'next_up']].assign(**scores)
    metrics = {}
    for name in scores:
        keep = result_rows[name].notna()
        selected = result_rows.loc[keep]
        assert len(selected) or name.endswith('patterns')
        metrics[name] = dict(score(selected.next_up, selected[name]), coverage=float(keep.mean()),
                             always_up_same_rows=float(selected.next_up.mean()))
    summary = {'target': 'Adjusted close strictly higher on the next US trading session; flat is not up. No return-magnitude filter.',
               'window': WINDOW, 'image_size': SIZE, 'seed': SEED, 'cohort': symbols()[1], 'unavailable': missing,
               'stocks_scored': int(test.ticker.nunique()), 'splits': {name: {'n': len(part), 'start': str(part.end_date.min().date()),
               'last_target': str(part.target_date.max().date()), 'up_fraction': float(part.next_up.mean())} for name,part in rows.groupby('split')},
               'test_dates': int(test.end_date.nunique()), 'flat_test_returns': int((test.r1_pct == 0).sum()),
               'validation_auc_by_epoch': histories, 'lightgbm_iterations': best_iteration, 'metrics': metrics,
               'cnn_minus_always_up': paired_interval(result_rows, 'resnet18_CVI', 'always_up'),
               'cnn_minus_lightgbm': paired_interval(result_rows, 'resnet18_CVI', 'lightgbm')}
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    result_rows.to_csv(out/'daily_panel_predictions.csv.gz', index=False, compression='gzip', date_format='%Y-%m-%d', float_format='%.9g')
    (out/'daily_panel.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
