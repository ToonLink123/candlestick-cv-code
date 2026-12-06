import json, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from common import OUT
from patterns import PATTERNS, BULLISH, BEARISH
from rendered_data import build_samples, RenderedCharts
from models import resnet18

odir = os.path.join(OUT, 'pattern_strategy'); os.makedirs(odir, exist_ok=True)
SIGN = np.array([1 if p in BULLISH else (-1 if p in BEARISH else 0) for p in PATTERNS])


def table(s, col):
    rows, base_up, base_ret = [], s.up.mean(), s.pct_return.mean()
    for k, name in enumerate(PATTERNS):
        d = s[s[col] == k]
        if len(d) < 2:
            continue
        r, up = d.pct_return.values, d.up.mean()
        exp = 'up' if name in BULLISH else ('down' if name in BEARISH else '-')
        rows.append(dict(pattern=name, n=int(len(d)), mean_ret=float(r.mean()), se_ret=float(r.std(ddof=1) / np.sqrt(len(d))),
                         p_up=float(up), se_up=float(np.sqrt(up * (1 - up) / len(d))), expected=exp,
                         hit_rate=float(up) if exp == 'up' else (float(1 - up) if exp == 'down' else None),
                         excess_ret=float(r.mean() - base_ret)))
    return {'base_p_up': float(base_up), 'base_mean_ret': float(base_ret), 'n': int(len(s)), 'rows': rows}


def signal_score(s, col):
    sg = SIGN[s[col].values]
    m = sg != 0
    correct = ((sg[m] > 0) == (s.up.values[m] == 1))
    bull, bear = sg == 1, sg == -1
    return {'coverage': float(m.mean()), 'n_signals': int(m.sum()), 'dir_acc': float(correct.mean()),
            'bull_hit': float(s.up.values[bull].mean()), 'bear_hit': float(1 - s.up.values[bear].mean()),
            'base_p_up': float(s.up.mean()),
            'naive_acc_same_windows': float(max(s.up.values[m].mean(), 1 - s.up.values[m].mean()))}


def main():
    s = build_samples()
    s = s[s.split != 'gap']
    res = {'rules_all_years': table(s, 'pattern'), 'rules_train_years': table(s[s.split != 'test'], 'pattern'),
           'rules_test_years': table(s[s.split == 'test'], 'pattern'),
           'rules_signal_all': signal_score(s, 'pattern'), 'rules_signal_test': signal_score(s[s.split == 'test'], 'pattern')}

    te = s[s.split == 'test']
    f = os.path.join(odir, 'cnn_pred_test.npz')
    if os.path.exists(f):
        z = np.load(f)
        assert np.array_equal(z['idx'], te.index.values), 'cached CNN predictions do not match the test windows'
        pred = z['pred']
    else:
        model = resnet18(len(PATTERNS), pretrained=False)
        model.load_state_dict(torch.load(os.path.join(OUT, 'pattern_cnn', 'best.pt'), weights_only=True))
        model = model.cuda().eval().to(memory_format=torch.channels_last)
        dl = torch.utils.data.DataLoader(RenderedCharts(te, 'CV', 20, 'pattern'), batch_size=512, num_workers=24)
        out = []
        with torch.no_grad():
            for x, _, _ in dl:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out.append(model(x.cuda().to(memory_format=torch.channels_last)).float().argmax(1).cpu().numpy())
        pred = np.concatenate(out)
        np.savez_compressed(f, idx=te.index.values, pred=pred)
    te = te.assign(cnn=pred)
    res['cnn_test_years'] = table(te, 'cnn')
    res['cnn_signal_test'] = signal_score(te, 'cnn')
    cm = confusion_matrix(te.pattern, te.cnn, labels=range(len(PATTERNS)))
    pr, rc, f1, _ = precision_recall_fscore_support(te.pattern, te.cnn, labels=range(len(PATTERNS)), zero_division=0)
    res['cnn_vs_rules_natural'] = {'acc': float((te.pattern == te.cnn).mean()), 'confusion': cm.tolist(),
                                   'precision': pr.tolist(), 'recall': rc.tolist(), 'f1': f1.tolist()}
    json.dump(res, open(os.path.join(odir, 'results.json'), 'w'), indent=1, allow_nan=False)
    for k in ('rules_signal_all', 'rules_signal_test', 'cnn_signal_test'):
        print(k, res[k])
    print(pd.DataFrame(res['rules_all_years']['rows']).to_string())
    print(pd.DataFrame(res['cnn_test_years']['rows']).to_string())


if __name__ == '__main__':
    main()
