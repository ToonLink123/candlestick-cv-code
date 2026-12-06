import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from common import OUT
from models import resnet18

p = argparse.ArgumentParser()
p.add_argument('--data', default='sp500', choices=['sp500', 'render', 'pattern'])
p.add_argument('--target', default='up')
p.add_argument('--variant', default='CVI')
p.add_argument('--window', type=int, default=20)
p.add_argument('--n_train', type=int, default=0, help='random subset of the training split (0 = all)')
p.add_argument('--n_val', type=int, default=0, help='random subset of the validation split (0 = all)')
p.add_argument('--n_test', type=int, default=0, help='random subset of the test split (0 = all)')
p.add_argument('--epochs', type=int, default=3)
p.add_argument('--evals_per_epoch', type=int, default=2)
p.add_argument('--bs', type=int, default=256)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--wd', type=float, default=0.01)
p.add_argument('--size', type=int, default=224)
p.add_argument('--scratch', action='store_true', help='random init instead of ImageNet weights')
p.add_argument('--workers', type=int, default=44)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--name', required=True)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
odir = os.path.join(OUT, a.name); os.makedirs(odir, exist_ok=True)
dev = 'cuda'

if a.data == 'sp500':
    from sp500_data import load_meta, SP500Images
    meta = load_meta()
    make = lambda df: SP500Images(df, a.target, a.size)
elif a.data == 'render':
    from rendered_data import matched_samples, RenderedCharts
    meta = matched_samples()
    meta['split'] = meta['ds_split']
    make = lambda df: RenderedCharts(df, a.variant, a.window, a.target, a.size)
else:
    from rendered_data import RenderedCharts
    from build_pattern_set import pattern_set
    meta = pattern_set()
    a.target = 'pattern'
    make = lambda df: RenderedCharts(df, 'CV', 20, 'pattern', a.size)

rng = np.random.RandomState(a.seed)
def subset(df, n):
    return df.iloc[np.sort(rng.choice(len(df), n, replace=False))] if n and n < len(df) else df
tr = subset(meta[meta.split == 'train'], a.n_train)
va = subset(meta[meta.split == 'val'], a.n_val)
te = subset(meta[meta.split == 'test'], a.n_test)
n_cls = int(meta[a.target].max()) + 1
print(f'{a.name}: train {len(tr)}  val {len(va)}  test {len(te)}  classes {n_cls}', flush=True)

def loader(df, shuffle):
    return torch.utils.data.DataLoader(make(df), batch_size=a.bs, shuffle=shuffle, num_workers=a.workers,
                                       pin_memory=True, drop_last=shuffle, persistent_workers=False,
                                       prefetch_factor=4)

model = resnet18(n_cls, pretrained=not a.scratch).to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
tl = loader(tr, True)
total = a.epochs * len(tl)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)


@torch.no_grad()
def predict(df):
    model.eval()
    probs, idx = [], []
    for x, y, i in loader(df, False):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x.to(dev, non_blocking=True).to(memory_format=torch.channels_last))
        probs.append(F.softmax(out.float(), 1).cpu().numpy()); idx.append(i.numpy())
    model.train()
    return np.concatenate(probs), np.concatenate(idx)


def metrics(df, probs):
    y = df[a.target].values
    pred = probs.argmax(1)
    m = {'n': int(len(y)), 'acc': float(accuracy_score(y, pred)),
         'nll': float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, 1)).mean()),
         'confusion': confusion_matrix(y, pred, labels=list(range(n_cls))).tolist(),
         'majority_acc': float(np.bincount(y, minlength=n_cls).max() / len(y))}
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(n_cls)), zero_division=0)
    m.update(precision=pr.tolist(), recall=rc.tolist(), f1=f1.tolist(), macro_f1=float(f1.mean()))
    if n_cls == 2:
        m['auc'] = float(roc_auc_score(y, probs[:, 1]))
        m['pred_up_rate'] = float(pred.mean())
    elif a.target == 'label6':
        up = (y >= 3).astype(int); pu = probs[:, 3:].sum(1)
        m['dir_acc'] = float(((pu > 0.5) == up).mean())
        m['dir_auc'] = float(roc_auc_score(up, pu)) if len(np.unique(up)) == 2 else None
    return m


hist, best, step, t0 = [], -1, 0, time.time()
eval_every = max(1, len(tl) // a.evals_per_epoch)
sel_key = 'auc' if n_cls == 2 else ('dir_auc' if a.target == 'label6' else 'acc')
run_loss = []
for ep in range(a.epochs):
    for x, y, _ in tl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
        run_loss.append(loss.item())
        if step % 100 == 0:
            print(f'ep {ep} step {step}/{total} loss {np.mean(run_loss[-100:]):.4f} {(time.time()-t0)/step*1000:.0f}ms/step', flush=True)
        if step % eval_every == 0 or step == total:
            pv, _ = predict(va)
            mv = metrics(va, pv)
            h = {'step': step, 'epoch': step / len(tl), 'train_loss': float(np.mean(run_loss[-eval_every:])),
                 'val_loss': mv['nll'], 'val_acc': mv['acc'], 'val_sel': mv.get(sel_key, mv['acc'])}
            hist.append(h); print(h, flush=True)
            if h['val_sel'] > best:
                best = h['val_sel']; torch.save(model.state_dict(), os.path.join(odir, 'best.pt'))

model.load_state_dict(torch.load(os.path.join(odir, 'best.pt'), weights_only=True))
res = {'args': vars(a), 'history': hist, 'train_time_s': time.time() - t0, 'select_on': sel_key}
for nm, df in (('val', va), ('test', te)):
    pr, idx = predict(df)
    res[nm] = metrics(df, pr)
    np.savez_compressed(os.path.join(odir, f'pred_{nm}.npz'), idx=idx, prob=pr.astype(np.float32))
    print(nm, {k: v for k, v in res[nm].items() if k not in ('confusion',)}, flush=True)
json.dump(res, open(os.path.join(odir, 'metrics.json'), 'w'), indent=1)
