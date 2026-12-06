import json, os, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import lightgbm as lgb
from common import OUT, CACHE
from rendered_data import load_prices, matched_samples

W = 20
odir = os.path.join(OUT, 'numeric'); os.makedirs(odir, exist_ok=True)


def rolling_mean_flat(x, n):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan); out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def features(P, g):
    o, h, l, c, v = P['o'], P['h'], P['l'], P['c'], P['v']
    lag = np.arange(W - 1, -1, -1)
    G = g[:, None] - lag[None, :]
    ct = c[g][:, None]
    F = [o[G] / ct - 1, h[G] / ct - 1, l[G] / ct - 1, c[G] / ct - 1]
    vw = v[G] + 1.0
    F.append(np.log(vw / vw.mean(1, keepdims=True)))
    names = [f'{k}_{i}' for k in 'ohlc' for i in range(W)] + [f'vol_{i}' for i in range(W)]
    lr1 = np.zeros_like(c); lr1[1:] = np.log(c[1:] / c[:-1])
    d = np.zeros_like(c); d[1:] = c[1:] - c[:-1]
    gain = rolling_mean_flat(np.maximum(d, 0), 14); loss = rolling_mean_flat(np.maximum(-d, 0), 14)
    rsi = 100 - 100 / (1 + gain / (loss + 1e-12))
    pc = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = rolling_mean_flat(tr, 14)
    vol20 = np.sqrt(np.maximum(rolling_mean_flat(lr1 ** 2, 20) - rolling_mean_flat(lr1, 20) ** 2, 0))
    ind = {
        'c_ma5': c / P['ma5'] - 1, 'c_ma20': c / P['ma20'] - 1, 'c_ma60': c / P['ma60'] - 1, 'c_ma120': c / P['ma120'] - 1,
        'bb_pctb': (c - (P['ma20'] - 2 * P['sd20'])) / (4 * P['sd20'] + 1e-12), 'rsi14': rsi, 'atr14': atr / c,
        'vol20': vol20, 'ret5': c / np.roll(c, 5) - 1, 'ret20': c / np.roll(c, 20) - 1, 'ret60': c / np.roll(c, 60) - 1,
        'vratio_5_60': rolling_mean_flat(v, 5) / (rolling_mean_flat(v, 60) + 1),
    }
    for k, a in ind.items():
        F.append(a[g][:, None]); names.append(k)
    X = np.concatenate(F, 1).astype(np.float32)
    X[~np.isfinite(X)] = 0
    return X, names


def metrics(y, p):
    pred = (p > 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {'n': int(len(y)), 'acc': float(accuracy_score(y, pred)), 'auc': float(roc_auc_score(y, p)) if len(set(p)) > 1 else 0.5,
            'precision': pr.tolist(), 'recall': rc.tolist(), 'f1': f1.tolist(), 'macro_f1': float(f1.mean()),
            'confusion': confusion_matrix(y, pred, labels=[0, 1]).tolist(), 'pred_up_rate': float(pred.mean())}


def main():
    t0 = time.time()
    P = load_prices(); m = matched_samples()
    f = os.path.join(CACHE, 'numeric_X.npy')
    if os.path.exists(f):
        X = np.load(f); names = json.load(open(f + '.names.json'))
    else:
        X, names = features(P, m['g'].values); np.save(f, X); json.dump(names, open(f + '.names.json', 'w'))
    y = m['ds_up'].values
    sp = m['ds_split'].values
    tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    print('features', X.shape, f'{time.time()-t0:.0f}s', flush=True)
    rng = np.random.RandomState(0)
    tr300 = np.where(tr)[0][np.sort(rng.choice(tr.sum(), 300000, replace=False))]
    res, preds = {}, {}

    def record(name, pv, pt, extra=None):
        res[name] = {'val': metrics(y[va], pv), 'test': metrics(y[te], pt)}
        if extra: res[name].update(extra)
        preds[name] = pt.astype(np.float32)
        print(name, 'val acc %.4f auc %.4f | test acc %.4f auc %.4f' % (res[name]['val']['acc'], res[name]['val']['auc'],
              res[name]['test']['acc'], res[name]['test']['auc']), f'{time.time()-t0:.0f}s', flush=True)

    rs = np.random.RandomState(1)
    record('random', rs.rand(va.sum()), rs.rand(te.sum()))
    record('always_up', np.full(va.sum(), 0.51), np.full(te.sum(), 0.51))
    ri = names.index('ret20'); r5 = names.index('ret5')
    record('momentum_20d', 1 / (1 + np.exp(-50 * X[va, ri])), 1 / (1 + np.exp(-50 * X[te, ri])))
    record('reversal_5d', 1 / (1 + np.exp(50 * X[va, r5])), 1 / (1 + np.exp(50 * X[te, r5])))

    grid = {}
    for C in (1e-3, 1e-2, 1e-1, 1.0):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500)).fit(X[tr], y[tr])
        grid[C] = (roc_auc_score(y[va], lr.predict_proba(X[va])[:, 1]), lr)
        print('logreg C', C, 'val auc %.4f' % grid[C][0], flush=True)
    C = max(grid, key=lambda k: grid[k][0]); lr = grid[C][1]
    record('logreg', lr.predict_proba(X[va])[:, 1], lr.predict_proba(X[te])[:, 1],
           {'C': C, 'grid_val_auc': {str(k): float(v[0]) for k, v in grid.items()}})

    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), batch_size=1024, learning_rate_init=1e-3,
                                                        alpha=1e-3, max_iter=30, early_stopping=True, n_iter_no_change=4, random_state=0))
    mlp.fit(X[tr300], y[tr300]); record('mlp_300k', mlp.predict_proba(X[va])[:, 1], mlp.predict_proba(X[te])[:, 1])

    nj = int(os.environ.get('NJOBS', 12))
    configs = [dict(num_leaves=63, min_child_samples=500, learning_rate=0.03, colsample_bytree=0.8),
               dict(num_leaves=15, min_child_samples=2000, learning_rate=0.01, colsample_bytree=0.5),
               dict(num_leaves=7, min_child_samples=5000, learning_rate=0.01, colsample_bytree=0.5),
               dict(num_leaves=31, min_child_samples=2000, learning_rate=0.01, colsample_bytree=0.3)]
    for nm, idx in (('lgbm', np.where(tr)[0]), ('lgbm_300k', tr300)):
        best = None; gres = []
        for cfg in configs:
            clf = lgb.LGBMClassifier(n_estimators=4000, subsample=0.8, subsample_freq=1, reg_lambda=5.0, n_jobs=nj, verbose=-1, **cfg)
            clf.fit(X[idx], y[idx], eval_set=[(X[va], y[va])], eval_metric='auc', callbacks=[lgb.early_stopping(200, verbose=False)])
            auc = roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1])
            gres.append(dict(cfg, val_auc=float(auc), best_iter=int(clf.best_iteration_)))
            print(nm, cfg, 'val auc %.4f iters %d' % (auc, clf.best_iteration_), flush=True)
            if best is None or auc > best[0]:
                best = (auc, clf, cfg)
        clf = best[1]
        imp = dict(sorted(zip(names, clf.booster_.feature_importance('gain').tolist()), key=lambda t: -t[1])[:25])
        record(nm, clf.predict_proba(X[va])[:, 1], clf.predict_proba(X[te])[:, 1],
               {'best_iter': int(clf.best_iteration_), 'config': best[2], 'grid': gres, 'top_gain': imp})

    json.dump(res, open(os.path.join(odir, 'metrics.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(odir, 'pred_test.npz'), matched_idx=np.where(te)[0], **preds)
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
