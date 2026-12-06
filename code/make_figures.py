import json, os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_recall_fscore_support
from common import OUT, CLASS6
from patterns import PATTERNS

FIG = os.path.join(OUT, 'figs'); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
J = lambda *p: json.load(open(os.path.join(OUT, *p)))
ex = lambda *p: os.path.exists(os.path.join(OUT, *p))
NICE = {'random': 'Random guess', 'always_up': 'Always "up" (majority)', 'momentum_20d': '20-day momentum rule',
        'reversal_5d': '5-day reversal rule', 'logreg': 'Logistic regression (numeric)', 'mlp_300k': 'MLP (numeric, 300k)',
        'lgbm_300k': 'LightGBM (numeric, 300k)', 'lgbm': 'LightGBM (numeric, all)',
        'abl_C_20': 'CNN: our charts, candles only (300k)', 'abl_CV_20': 'CNN: our charts, + volume (300k)',
        'abl_CVI_20': 'CNN: our charts, + volume + MAs/BB (300k)', 'sp500_up': 'CNN: SP500-Chart-Dataset images (all)',
        'size_300000': 'CNN: SP500-Chart-Dataset images (300k)'}
S = {}


def matched_eval():
    from rendered_data import matched_samples
    m = matched_samples()
    te = m[m.ds_split == 'test']
    y = te.ds_up.values
    rows = []
    num = J('numeric', 'metrics.json')
    npz = np.load(os.path.join(OUT, 'numeric', 'pred_test.npz'))
    assert (npz['matched_idx'] == te.index.values).all()
    probs = {k: npz[k] for k in num}
    for name in ['abl_C_20', 'abl_CV_20', 'abl_CVI_20']:
        if ex(name, 'pred_test.npz'):
            z = np.load(os.path.join(OUT, name, 'pred_test.npz'))
            mp = pd.Series(z['prob'][:, 1], index=z['idx'])
            probs[name] = mp.loc[te.index].values
    for name in ['size_300000', 'sp500_up']:
        if ex(name, 'pred_test.npz'):
            z = np.load(os.path.join(OUT, name, 'pred_test.npz'))
            mp = pd.Series(z['prob'][:, 1], index=z['idx'])
            ok = te.sp_idx.isin(mp.index).values
            if ok.mean() > 0.99:
                pr = np.full(len(te), np.nan); pr[ok] = mp.loc[te.sp_idx.values[ok]].values
                probs[name] = pr
    for k, p in probs.items():
        ok = np.isfinite(p)
        pred = (p[ok] > 0.5).astype(int)
        rows.append(dict(model=k, label=NICE.get(k, k), n=int(ok.sum()), acc=accuracy_score(y[ok], pred),
                         auc=roc_auc_score(y[ok], p[ok]) if np.std(p[ok]) > 0 else 0.5,
                         macro_f1=f1_score(y[ok], pred, average='macro'), up_rate=pred.mean()))
    rs = np.random.RandomState(0)
    dates = te.end_date.values
    ud, inv = np.unique(dates, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(ud))]
    main = [k for k in ('sp500_up', 'abl_CVI_20', 'abl_CV_20', 'abl_C_20', 'lgbm', 'logreg', 'mlp_300k', 'reversal_5d') if k in probs]
    boots = {k: [] for k in main}; diffs = {k: [] for k in main if k != 'sp500_up'}
    for b in range(200):
        ii = np.concatenate([groups[g] for g in rs.randint(0, len(groups), len(groups))])
        a = {}
        for k in main:
            p = probs[k][ii]; ok = np.isfinite(p)
            a[k] = roc_auc_score(y[ii][ok], p[ok]); boots[k].append(a[k])
        for k in diffs:
            if 'sp500_up' in a:
                diffs[k].append(a['sp500_up'] - a[k])
    S['auc_ci'] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
    S['auc_diff_vs_cnn_ci'] = {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items() if v}
    df = pd.DataFrame(rows)
    order = ['random', 'always_up', 'momentum_20d', 'reversal_5d', 'logreg', 'mlp_300k', 'lgbm_300k', 'lgbm',
             'abl_C_20', 'abl_CV_20', 'abl_CVI_20', 'size_300000', 'sp500_up']
    df['o'] = df.model.map({k: i for i, k in enumerate(order)}); df = df.sort_values('o').drop(columns='o')
    S['matched_test'] = df.to_dict('records')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    col = ['#999999'] * 4 + ['#4c72b0'] * 4 + ['#dd8452'] * 3 + ['#c44e52'] * 2
    col = [col[order.index(k)] for k in df.model]
    for ax, metric, ref, title in ((axes[0], 'acc', df[df.model == 'always_up'].acc.values[0], 'Test accuracy'),
                                   (axes[1], 'auc', 0.5, 'Test ROC-AUC')):
        ax.barh(range(len(df)), df[metric], color=col)
        ax.axvline(ref, color='k', ls='--', lw=1)
        for i, v in enumerate(df[metric]):
            ax.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=8)
        lo = min(df[metric].min(), ref) - 0.02
        ax.set_xlim(lo, max(df[metric].max(), ref) + 0.02); ax.set_title(title)
    axes[0].set_yticks(range(len(df))); axes[0].set_yticklabels(df.label); axes[0].invert_yaxis()
    plt.suptitle(f'Up/down prediction on identical test samples (2023-2026, n={len(te):,}); grey=naive, blue=numeric ML, orange/red=CNN on images', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'main_comparison.png'), dpi=130); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ret = te.ds_pct.values
    for k, c in (('sp500_up', '#c44e52'), ('lgbm', '#4c72b0'), ('abl_CVI_20', '#dd8452')):
        if k not in probs: continue
        p = probs[k]; ok = np.isfinite(p)
        q = pd.qcut(pd.Series(p[ok]).rank(method='first'), 10, labels=False)
        mr = pd.Series(ret[ok]).groupby(q.values).mean()
        axes[0].plot(np.arange(1, 11), mr.values, 'o-', color=c, label=NICE[k])
        S.setdefault('decile_spread', {})[k] = float(mr.values[-1] - mr.values[0])
    axes[0].axhline(ret.mean(), color='k', ls='--', lw=1, label='all test samples')
    axes[0].set_xlabel('decile of predicted P(up)  (1 = most bearish)'); axes[0].set_ylabel('mean realised 5-day return (%)')
    axes[0].legend(fontsize=7); axes[0].set_title('Do higher P(up) predictions earn more?')
    mon = te.end_date.str[:7].values
    for k, c in (('sp500_up', '#c44e52'), ('lgbm', '#4c72b0')):
        if k not in probs: continue
        p = probs[k]; ok = np.isfinite(p)
        acc = pd.Series(((p > 0.5).astype(int) == y)[ok]).groupby(mon[ok]).mean()
        axes[1].plot(pd.to_datetime(acc.index), acc.values, color=c, label=NICE[k], lw=1.3)
    base = pd.Series(y).groupby(mon).mean()
    axes[1].plot(pd.to_datetime(base.index), np.maximum(base.values, 1 - base.values), color='grey', ls='--', lw=1, label='best constant guess (hindsight)')
    axes[1].plot(pd.to_datetime(base.index), base.values, color='#2ca02c', lw=1, ls=':', label='fraction of "up" samples')
    axes[1].set_ylabel('accuracy'); axes[1].legend(fontsize=7, loc='lower left'); axes[1].set_title('Monthly test accuracy')
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha='right')
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'deciles_monthly.png'), dpi=130); plt.close()
    S['top_gain_lgbm'] = num['lgbm'].get('top_gain')
    S['lgbm_best_iter'] = num['lgbm'].get('best_iter')
    S['numeric_val'] = {k: v['val'] for k, v in num.items()}


def confusion_plot(cm, labels, ax, title, norm=True):
    cm = np.array(cm, float)
    cmn = cm / cm.sum(1, keepdims=True) if norm else cm
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=7 if len(cm) > 4 else 10,
                    color='white' if cmn[i, j] > 0.6 else 'black')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title, fontsize=10)


def pattern_figs():
    m = J('pattern_cnn', 'metrics.json')
    S['pattern_cnn'] = {k: m['test'][k] for k in ('acc', 'macro_f1', 'precision', 'recall', 'f1', 'n')}
    S['pattern_cnn']['val_acc'] = m['val']['acc']; S['pattern_cnn']['history'] = m['history']; S['pattern_cnn']['train_time_s'] = m['train_time_s']
    lab = [p.replace('_', ' ') for p in PATTERNS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    confusion_plot(m['test']['confusion'], lab, axes[0], f'Balanced test set (n={m["test"]["n"]:,}), acc={m["test"]["acc"]:.3f}')
    if ex('pattern_strategy', 'results.json'):
        r = J('pattern_strategy', 'results.json')
        nat = r['cnn_vs_rules_natural']
        confusion_plot(nat['confusion'], lab, axes[1], f'All test-period charts, natural frequencies (acc={nat["acc"]:.3f})')
        S['pattern_natural'] = {k: nat[k] for k in ('acc', 'precision', 'recall', 'f1')}
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'pattern_confusion.png'), dpi=130); plt.close()
    if not ex('pattern_strategy', 'results.json'):
        return
    r = J('pattern_strategy', 'results.json')
    S['pattern_strategy'] = {k: r[k] for k in ('rules_signal_all', 'rules_signal_test', 'cnn_signal_test')}
    S['pattern_strategy']['rules_all_rows'] = r['rules_all_years']['rows']
    S['pattern_strategy']['cnn_test_rows'] = r['cnn_test_years']['rows']
    S['pattern_strategy']['base_all'] = r['rules_all_years']['base_p_up']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in ((axes[0], 'rules_all_years', 'Rule-detected patterns, all stocks 2010-2026'),
                           (axes[1], 'cnn_test_years', 'CNN-detected patterns, test period 2023-2026')):
        d = pd.DataFrame(r[key]['rows'])
        c = ['#2ca02c' if e == 'up' else ('#d62728' if e == 'down' else '#7f7f7f') for e in d.expected]
        ax.bar(range(len(d)), d.p_up, yerr=1.96 * d.se_up, color=c, capsize=3)
        ax.axhline(r[key]['base_p_up'], color='k', ls='--', lw=1, label=f'base rate {r[key]["base_p_up"]:.3f}')
        for i, (pu, n) in enumerate(zip(d.p_up, d.n)):
            ax.text(i, 0.405, f'n={n:,}', rotation=90, fontsize=7, ha='center', va='bottom', color='white')
        ax.set_xticks(range(len(d))); ax.set_xticklabels([p.replace('_', '\n') for p in d.pattern], fontsize=8)
        ax.set_ylim(0.40, 0.62); ax.set_ylabel('P(price higher 5 days later)'); ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    plt.suptitle('Green = textbook bullish pattern, red = textbook bearish pattern (error bars: 95% CI)', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'pattern_strategy.png'), dpi=130); plt.close()


def sp500_figs():
    if not ex('sp500_up', 'metrics.json'):
        return
    m = J('sp500_up', 'metrics.json')
    S['sp500_up'] = {k: m[k] for k in ('val', 'test', 'history', 'train_time_s')}
    h = pd.DataFrame(m['history'])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(h.epoch, h.train_loss, 'o-', label='train'); axes[0].plot(h.epoch, h.val_loss, 's-', label='validation')
    axes[0].set_xlabel('epoch'); axes[0].set_ylabel('cross-entropy'); axes[0].legend(); axes[0].set_title('Loss')
    axes[1].plot(h.epoch, h.val_sel, 's-', color='#c44e52'); axes[1].axhline(0.5, color='k', ls='--', lw=1)
    axes[1].set_xlabel('epoch'); axes[1].set_ylabel('validation ROC-AUC'); axes[1].set_title('Validation AUC (model selection)')
    labs = ['down', 'up']
    confusion_plot(m['test']['confusion'], labs, axes[2], f'Test confusion (acc={m["test"]["acc"]:.3f})')
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'sp500_curves.png'), dpi=130); plt.close()
    if ex('sp500_6cls', 'metrics.json'):
        m6 = J('sp500_6cls', 'metrics.json')
        S['sp500_6cls'] = {k: m6['test'][k] for k in ('acc', 'macro_f1', 'dir_acc', 'dir_auc', 'majority_acc', 'f1')}
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        confusion_plot(m6['test']['confusion'], CLASS6, ax, f'6-class test (acc={m6["test"]["acc"]:.3f}, majority={m6["test"]["majority_acc"]:.3f})')
        plt.tight_layout(); plt.savefig(os.path.join(FIG, 'sp500_6cls_confusion.png'), dpi=130); plt.close()


def sweeps():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, '*', 'metrics.json'))):
        n = os.path.basename(os.path.dirname(f))
        if n in ('numeric',) or n.startswith('pattern'):
            continue
        m = json.load(open(f))
        a = m['args']
        rows.append(dict(name=n, n_train=a['n_train'] or 'all', lr=a['lr'], scratch=a['scratch'], data=a['data'], variant=a['variant'],
                         window=a['window'], epochs=a['epochs'], val_auc=m['val'].get('auc', m['val'].get('dir_auc')), val_acc=m['val']['acc'],
                         test_auc=m['test'].get('auc', m['test'].get('dir_auc')), test_acc=m['test']['acc'],
                         test_majority=m['test']['majority_acc'], time_min=m['train_time_s'] / 60))
    df = pd.DataFrame(rows); S['runs'] = df.to_dict('records')
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    sz = df[df.name.str.startswith('size_')].copy()
    if 'sp500_up' in df.name.values:
        sz = pd.concat([sz, df[df.name == 'sp500_up'].assign(n_train=923919)])
    sz['n'] = sz.n_train.astype(int); sz = sz.sort_values('n')
    axes[0].semilogx(sz.n, sz.val_auc, 'o-', label='validation AUC (2021-22)'); axes[0].semilogx(sz.n, sz.test_auc, 's-', label='test AUC (2023-26)')
    axes[0].axhline(0.5, color='k', ls='--', lw=1); axes[0].set_xlabel('training charts'); axes[0].set_ylabel('ROC-AUC')
    axes[0].legend(fontsize=8); axes[0].set_title('Effect of training-set size')
    lr = df[df.name.str.startswith('lr_') | (df.name == 'size_100000') | (df.name == 'scratch_100000')].copy()
    lr['lab'] = [('scratch, lr=%g' % r.lr) if r.scratch else ('pretrained, lr=%g' % r.lr) for r in lr.itertuples()]
    lr = lr.sort_values(['scratch', 'lr'])
    x = np.arange(len(lr))
    axes[1].bar(x - 0.2, lr.val_auc, 0.4, label='val AUC'); axes[1].bar(x + 0.2, lr.test_auc, 0.4, label='test AUC')
    axes[1].set_xticks(x); axes[1].set_xticklabels(lr.lab, rotation=20, fontsize=8); axes[1].set_ylim(0.45, 0.58)
    axes[1].axhline(0.5, color='k', ls='--', lw=1); axes[1].legend(fontsize=8); axes[1].set_title('Learning rate / ImageNet pre-training (100k charts)')
    ab = df[df.name.str.startswith('abl_')].copy()
    ab['lab'] = ab.variant + ', ' + ab.window.astype(str) + 'd'
    ab = ab.sort_values(['variant', 'window'])
    x = np.arange(len(ab))
    axes[2].bar(x - 0.2, ab.val_auc, 0.4, label='val AUC'); axes[2].bar(x + 0.2, ab.test_auc, 0.4, label='test AUC')
    axes[2].set_xticks(x); axes[2].set_xticklabels(ab.lab, fontsize=8); axes[2].set_ylim(0.45, 0.58)
    axes[2].axhline(0.5, color='k', ls='--', lw=1); axes[2].legend(fontsize=8)
    axes[2].set_title('Visual information & window length (our charts)')
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'param_sweeps.png'), dpi=130); plt.close()


def samples_fig():
    from sp500_data import load_meta, SP500Images
    from rendered_data import matched_samples, RenderedCharts
    meta = load_meta(); rng = np.random.RandomState(3)
    te = meta[meta.split == 'test']
    ds = SP500Images(te, 'label6', 480)
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.4))
    for k in range(6):
        j = rng.choice(np.where(te.label6.values == k)[0])
        axes[k].imshow(ds.raw(j)); axes[k].set_xticks([]); axes[k].set_yticks([])
        axes[k].set_title(f'{CLASS6[k]}\n{te.ticker.values[j]} {te.end_date.values[j]} (r={te.pct_return.values[j]:+.1f}%)', fontsize=8)
    plt.suptitle('SP500-Chart-Dataset samples (20 trading days, label = return over the NEXT 5 days)', fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.9]); plt.savefig(os.path.join(FIG, 'dataset_samples.png'), dpi=110); plt.close()
    m = matched_samples(); mt = m[(m.ds_split == 'test') & (m.ticker == 'AAPL')]
    r = mt.iloc[[len(mt) // 3]]
    imgs = [SP500Images(meta.loc[[r.sp_idx.values[0]]], 'up', 224).raw(0)]
    titles = ['SP500-Chart-Dataset\n(mplfinance)']
    for v, w in (('C', 20), ('CV', 20), ('CVI', 20), ('CVI', 5), ('CVI', 60)):
        imgs.append(RenderedCharts(r, v, w, 'ds_up').raw(0)); titles.append(f'our renderer: {v}, {w} days')
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.4))
    for a, im, t in zip(axes, imgs, titles):
        a.imshow(im); a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([])
    plt.suptitle(f'Same sample (AAPL, window ending {r.end_date.values[0]}) in every input representation. C=candles, V=volume, I=MA5/60/120 + Bollinger band', fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.9]); plt.savefig(os.path.join(FIG, 'render_variants.png'), dpi=110); plt.close()


def teaser():
    import torch
    from gradcam import load, cams_for, overlay
    from sp500_data import load_meta, SP500Images
    from build_pattern_set import pattern_set
    from rendered_data import RenderedCharts
    meta = load_meta(); te = meta[meta.split == 'test']
    fig = plt.figure(figsize=(15, 4.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25])
    ps = pattern_set(); pt = ps[(ps.split == 'test') & (ps.pattern == PATTERNS.index('bullish_engulfing'))]
    model, gc = load('pattern_cnn', len(PATTERNS))
    cam, p, pr, img = cams_for(RenderedCharts(pt, 'CV', 20, 'pattern'), np.array([3]), gc)
    ax = fig.add_subplot(gs[0]); overlay(ax, img[0], cam[0], f'(a) Pattern CNN: "{PATTERNS[pr[0]].replace("_", " ")}" ({p[0].max():.0%})')
    del model, gc; torch.cuda.empty_cache()
    model, gc = load('sp500_up', 2)
    j = int(np.random.RandomState(7).choice(len(te)))
    cam, p, pr, img = cams_for(SP500Images(te.iloc[[j]], 'up'), np.array([0]), gc)
    ax = fig.add_subplot(gs[1]); ax.imshow(img[0]); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'(b) Input: {te.ticker.values[j]}, 20 days to {te.end_date.values[j]}', fontsize=8)
    ax = fig.add_subplot(gs[2]); overlay(ax, img[0], cam[0], f'(c) Up/down CNN Grad-CAM: P(up)={p[0, 1]:.2f}, actual {te.pct_return.values[j]:+.1f}%')
    ax = fig.add_subplot(gs[3])
    vals = [('pattern\nrecognition', S['pattern_cnn']['acc'], 1 / 8)]
    mt = {r['model']: r for r in S.get('matched_test', [])}
    if 'sp500_up' in mt:
        vals.append(('5-day direction\n(CNN, images)', mt['sp500_up']['acc'], mt['always_up']['acc']))
        vals.append(('5-day direction\n(LightGBM, numbers)', mt['lgbm']['acc'], mt['always_up']['acc']))
    x = np.arange(len(vals))
    ax.bar(x - 0.18, [v[1] for v in vals], 0.36, color='#c44e52', label='model')
    ax.bar(x + 0.18, [v[2] for v in vals], 0.36, color='#999999', label='naive baseline')
    for i, v in enumerate(vals):
        ax.text(i - 0.18, v[1] + 0.01, f'{v[1]:.1%}', ha='center', fontsize=8); ax.text(i + 0.18, v[2] + 0.01, f'{v[2]:.1%}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vals], fontsize=8); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title('(d) Test accuracy: seeing patterns is easy, profiting from them is not', fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'teaser.png'), dpi=140); plt.close()


def pipeline_fig():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(13, 4.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4); ax.axis('off')
    def box(x, y, w, h, txt, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.12', fc=c, ec='#333333', lw=1))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8.5)
    def arr(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=1.2, color='#333333'))
    box(0.1, 3.0, 2.2, 1.1, 'Yahoo Finance OHLCV\n490 S&P 500 stocks\n2009-2026', '#eaf2fb')
    box(0.1, 1.2, 2.2, 1.1, 'SP500-Chart-Dataset [1]\n1.37M chart PNGs\n+ 5-day return labels', '#eaf2fb')
    box(2.9, 3.0, 2.3, 1.1, 'Our NumPy renderer\n(C / CV / CVI charts,\n5/20/60-day windows)', '#fff4e5')
    box(2.9, 1.9, 2.3, 0.8, 'Rule-based pattern\nlabeller (8 classes)', '#fff4e5')
    box(2.9, 0.4, 2.3, 1.1, '112 numerical features\n(same 20-day window\n+ indicators)', '#fff4e5')
    box(5.9, 2.4, 2.4, 1.6, 'ResNet-18 (ImageNet\npre-trained, fine-tuned)\n+ Grad-CAM', '#fdeaea')
    box(5.9, 0.4, 2.4, 1.1, 'LogReg / MLP /\nLightGBM', '#eaf6ea')
    box(9.0, 3.3, 3.8, 0.9, 'Exp 1: which pattern is on the last candle?', '#f2f2f2')
    box(9.0, 2.2, 3.8, 0.9, 'Exp 2: do detected patterns predict\nthe next 5 days?', '#f2f2f2')
    box(9.0, 1.1, 3.8, 0.9, 'Exp 3: up/down in 5 days, directly\nfrom the chart (+ visual ablation)', '#f2f2f2')
    box(9.0, 0.05, 3.8, 0.85, 'Exp 4: same task from numbers\n(identical samples & labels)', '#f2f2f2')
    arr(2.3, 3.55, 2.9, 3.55); arr(2.3, 3.3, 2.9, 2.3); arr(2.3, 3.1, 2.9, 1.0)
    arr(5.2, 3.5, 5.9, 3.3); arr(5.2, 2.3, 5.9, 2.9); ax.plot([2.3, 5.55], [1.75, 1.75], color='#333333', lw=1.2); arr(5.55, 1.75, 5.95, 2.45); arr(5.2, 0.95, 5.9, 0.95)
    arr(8.3, 3.5, 9.0, 3.75); arr(8.3, 3.1, 9.0, 2.65); arr(8.3, 2.7, 9.0, 1.55); arr(8.3, 0.95, 9.0, 0.5)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'pipeline.png'), dpi=140); plt.close()


if __name__ == '__main__':
    pipeline_fig()
    pattern_figs()
    sp500_figs()
    sweeps()
    matched_eval()
    samples_fig()
    try:
        teaser()
    except Exception as e:
        print('teaser failed', e)
    if ex('gradcam_summary.json'):
        S['gradcam'] = J('gradcam_summary.json')
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        return o
    json.dump(clean(S), open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, allow_nan=False)
    print('figures written to', FIG)
