import json, os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import OUT
from models import resnet18

FIG = os.path.join(OUT, 'figs'); os.makedirs(FIG, exist_ok=True)


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, 'acts', o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, 'grads', go[0]))

    def __call__(self, x, cls=None):
        self.model.zero_grad()
        out = self.model(x)
        prob = F.softmax(out, 1)
        if cls is None:
            cls = out.argmax(1)
        out.gather(1, cls[:, None]).sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1)[0][:, None, None] + 1e-8)
        return cam.detach().cpu().numpy(), prob.detach().cpu().numpy(), cls.cpu().numpy()


def load(name, n_cls):
    m = resnet18(n_cls, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(OUT, name, 'best.pt'), weights_only=True))
    m = m.cuda().eval()
    return m, GradCAM(m, m.layer4)


def cams_for(ds, rows, gc, bs=64, cls=None):
    cams, probs, preds, imgs = [], [], [], []
    for i in range(0, len(rows), bs):
        b = [ds[j] for j in rows[i:i + bs]]
        x = torch.stack([t[0] for t in b]).cuda().requires_grad_(False)
        c = None if cls is None else torch.full((len(b),), cls, device='cuda')
        cam, p, pr = gc(x, c)
        cams.append(cam); probs.append(p); preds.append(pr)
        imgs += [ds.raw(j) for j in rows[i:i + bs]]
    return np.concatenate(cams), np.concatenate(probs), np.concatenate(preds), np.stack(imgs)


def overlay(ax, img, cam, title=None, color='black'):
    ax.imshow(img); ax.imshow(cam, cmap='jet', alpha=0.40, vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8, color=color)


def main():
    import pandas as pd
    from patterns import PATTERNS
    from rendered_data import RenderedCharts, matched_samples
    from build_pattern_set import pattern_set
    from sp500_data import load_meta, SP500Images
    rng = np.random.RandomState(0)
    summary = {}

    ps = pattern_set(); te = ps[ps.split == 'test']
    ds = RenderedCharts(te, 'CV', 20, 'pattern')
    model, gc = load('pattern_cnn', len(PATTERNS))
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6))
    prof = {}
    for k, name in enumerate(PATTERNS):
        rows = np.where(te.pattern.values == k)[0]
        rows = rng.choice(rows, min(256, len(rows)), replace=False)
        cam, p, pr, imgs = cams_for(ds, rows, gc)
        col = cam.mean(1)
        prof[name] = (col.mean(0)).tolist()
        last3 = col[:, int(224 * 17 / 20):].sum(1) / (col.sum(1) + 1e-8)
        summary.setdefault('pattern_cam_last3_frac', {})[name] = float(last3.mean())
        ok = np.where(pr == k)[0]
        for r, j in enumerate(ok[:2]):
            overlay(axes[r, k], imgs[j], cam[j], name.replace('_', ' ') if r == 0 else None)
    plt.suptitle('Grad-CAM of the pattern CNN (test charts, correctly classified). Dashed region = last 3 candles', fontsize=10)
    for ax in axes.ravel():
        ax.axvline(224 * 17 / 20, color='w', ls='--', lw=0.8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'gradcam_patterns.png'), dpi=130); plt.close()
    summary['pattern_cam_profile'] = prof

    pc = np.load(os.path.join(OUT, 'pattern_cnn', 'pred_test.npz'))
    pmap = dict(zip(pc['idx'], pc['prob'].argmax(1)))
    te = te.assign(pred=[pmap[i] for i in te.index])
    wrong = np.where(te.pred.values != te.pattern.values)[0]
    right = np.where(te.pred.values == te.pattern.values)[0]
    sel = list(rng.choice(right, 6, replace=False)) + list(rng.choice(wrong, 6, replace=False))
    cam, p, pr, imgs = cams_for(ds, np.array(sel), gc)
    fig, axes = plt.subplots(2, 6, figsize=(14, 6.4))
    for a, j in zip(axes.ravel(), range(12)):
        t, q = PATTERNS[te.pattern.values[sel[j]]], PATTERNS[pr[j]]
        a.imshow(imgs[j]); a.set_xticks([]); a.set_yticks([])
        a.set_title(f'true: {t}\npred: {q}', fontsize=8, color='green' if t == q else 'red')
    plt.suptitle('Pattern CNN examples: top row correct, bottom row errors', fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3); plt.savefig(os.path.join(FIG, 'pattern_examples.png'), dpi=130); plt.close()
    del model, gc; torch.cuda.empty_cache()

    meta = load_meta()
    for name, mk in (('sp500_up', lambda df: SP500Images(df, 'up')),
                     ('abl_CVI_20', None)):
        if not os.path.exists(os.path.join(OUT, name, 'best.pt')):
            continue
        if name == 'sp500_up':
            df = meta[meta.split == 'test']; ds = mk(df)
        else:
            df = matched_samples(); df = df[df.ds_split == 'test']; ds = RenderedCharts(df, 'CVI', 20, 'ds_up')
        model, gc = load(name, 2)
        rows = rng.choice(len(df), 2048, replace=False)
        cam, p, pr, imgs = cams_for(ds, rows, gc, cls=None)
        y = df['up' if name == 'sp500_up' else 'ds_up'].values[rows]
        mean_cam = cam.mean(0)
        np.save(os.path.join(OUT, name, 'mean_cam.npy'), mean_cam)
        col = cam.mean(1)
        summary[name + '_cam_col_profile'] = col.mean(0)[::8].tolist()
        summary[name + '_cam_last25pct_frac'] = float((col[:, 168:].sum(1) / (col.sum(1) + 1e-8)).mean())
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        axes[0].imshow(imgs[0]); axes[0].set_title('example chart', fontsize=9)
        axes[1].imshow(imgs.mean(0).astype(np.uint8)); axes[1].imshow(mean_cam, cmap='jet', alpha=0.45)
        axes[1].set_title('mean Grad-CAM over 2,048 test charts', fontsize=9)
        axes[2].plot(np.arange(224) / 224 * 20, col.mean(0)); axes[2].set_xlabel('position in window (trading day)')
        axes[2].set_ylabel('mean CAM (column average)'); axes[2].set_title('horizontal attention profile', fontsize=9)
        for a in axes[:2]:
            a.set_xticks([]); a.set_yticks([])
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f'gradcam_mean_{name}.png'), dpi=130); plt.close()
        conf = p[:, 1]
        order = np.argsort(conf)
        picks = [('most confident UP, correct', [j for j in order[::-1] if y[j] == 1][:3]),
                 ('most confident UP, wrong', [j for j in order[::-1] if y[j] == 0][:3]),
                 ('most confident DOWN, correct', [j for j in order if y[j] == 0][:3]),
                 ('most confident DOWN, wrong', [j for j in order if y[j] == 1][:3])]
        fig, axes = plt.subplots(2, 6, figsize=(15, 6.2))
        for gi, (title, js) in enumerate(picks):
            for jj, j in enumerate(js):
                a = axes.ravel()[gi * 3 + jj]
                overlay(a, imgs[j], cam[j], f'{title}\nP(up)={conf[j]:.2f}', 'green' if 'correct' in title else 'red')
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f'qualitative_{name}.png'), dpi=120); plt.close()
        del model, gc; torch.cuda.empty_cache()
    json.dump(summary, open(os.path.join(OUT, 'gradcam_summary.json'), 'w'), indent=1)
    print({k: v for k, v in summary.items() if 'profile' not in k})


if __name__ == '__main__':
    main()
