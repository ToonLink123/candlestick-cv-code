import os
import numpy as np
import pandas as pd
from PIL import Image
from common import OUT, CLASS6
from patterns import PATTERNS

D = os.path.join(OUT, 'samples'); os.makedirs(D, exist_ok=True)


def main():
    from sp500_data import load_meta, SP500Images
    from rendered_data import RenderedCharts, matched_samples
    from build_pattern_set import pattern_set
    rng = np.random.RandomState(0)
    meta = load_meta(); te = meta[meta.split == 'test']
    ds = SP500Images(te, 'up', 480)
    os.makedirs(os.path.join(D, 'sp500_dataset_inputs'), exist_ok=True)
    for k in range(6):
        for j in rng.choice(np.where(te.label6.values == k)[0], 2, replace=False):
            Image.fromarray(ds.raw(j)).save(os.path.join(D, 'sp500_dataset_inputs', f'{CLASS6[k]}_{te.ticker.values[j]}_{te.end_date.values[j]}.png'))
    ps = pattern_set(); pt = ps[ps.split == 'test']
    os.makedirs(os.path.join(D, 'pattern_inputs'), exist_ok=True)
    for k, name in enumerate(PATTERNS):
        d = pt[pt.pattern == k]
        r = RenderedCharts(d, 'CV', 20, 'pattern')
        for j in rng.choice(len(d), 2, replace=False):
            Image.fromarray(r.raw(j)).save(os.path.join(D, 'pattern_inputs', f'{name}_{d.ticker.values[j]}_{d.end_date.values[j]}.png'))
    m = matched_samples(); mt = m[m.ds_split == 'test']
    os.makedirs(os.path.join(D, 'render_variants'), exist_ok=True)
    row = mt.iloc[[1000]]
    for v, w in (('C', 20), ('CV', 20), ('CVI', 20), ('CVI', 5), ('CVI', 60)):
        Image.fromarray(RenderedCharts(row, v, w, 'ds_up').raw(0)).save(os.path.join(D, 'render_variants', f'{row.ticker.values[0]}_{row.end_date.values[0]}_{v}_{w}d.png'))
    z = np.load(os.path.join(OUT, 'sp500_up', 'pred_test.npz')); cnn = pd.Series(z['prob'][:, 1], index=z['idx'])
    n = np.load(os.path.join(OUT, 'numeric', 'pred_test.npz'))
    out = mt[['ticker', 'end_date', 'ds_pct', 'ds_up']].rename(columns={'ds_pct': 'actual_5d_return_pct', 'ds_up': 'actual_up'}).copy()
    out['cnn_images_p_up'] = cnn.loc[mt.sp_idx.values].values
    out['lgbm_numeric_p_up'] = n['lgbm']; out['logreg_numeric_p_up'] = n['logreg']
    out.sample(2000, random_state=0).sort_values(['ticker', 'end_date']).to_csv(os.path.join(D, 'test_predictions_sample.csv'), index=False, float_format='%.4f')
    pc = np.load(os.path.join(OUT, 'pattern_cnn', 'pred_test.npz'))
    pp = pd.DataFrame({'idx': pc['idx'], 'pred': [PATTERNS[i] for i in pc['prob'].argmax(1)], 'confidence': pc['prob'].max(1)})
    pp = pp.merge(pt[['ticker', 'end_date', 'pattern']].assign(true=lambda d: d.pattern.map(dict(enumerate(PATTERNS)))), left_on='idx', right_index=True)
    pp[['ticker', 'end_date', 'true', 'pred', 'confidence']].to_csv(os.path.join(D, 'pattern_test_predictions.csv'), index=False, float_format='%.4f')
    print('samples written to', D)


if __name__ == '__main__':
    main()
