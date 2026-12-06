import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prices import HERE, SAMPLE, load, symbols


def check_labels(frame, calendar, panel):
    assert not frame.duplicated(['ticker', 'end_date']).any()
    for ticker, g in frame.groupby('ticker'):
        c = load(ticker, '2009-01-01' if ticker in panel else '2022-05-01').close.reindex(calendar)
        end = calendar.get_indexer(g.end_date)
        assert (end >= 0).all() and (end + 1 < len(calendar)).all()
        assert (calendar[end + 1] == g.target_date).all()
        adj0, adj1 = c.values[end], c.values[end + 1]
        assert np.isfinite(adj0).all() and np.isfinite(adj1).all()
        assert np.array_equal(g.next_up, adj1 > adj0)
        np.testing.assert_allclose(g.r1_pct, 100 * (adj1 / adj0 - 1), atol=1e-7, rtol=1e-7)


def check_scores(frame, methods):
    for name, entry in methods.items():
        keep = frame[name].notna()
        p, y = frame.loc[keep, name], frame.loc[keep, 'next_up']
        assert p.between(0., 1.).all() and entry['n'] == int(keep.sum())
        assert entry['correct'] == int(((p > .5) == y).sum())
        assert abs(entry['accuracy'] - entry['correct']/entry['n']) < 1e-12
        assert abs(entry['auc'] - roc_auc_score(y, p)) < 2e-6
        if 'coverage' in entry:
            assert abs(entry['coverage'] - keep.mean()) < 1e-12
            assert abs(entry['always_up_same_rows'] - y.mean()) < 1e-12


def main():
    out = HERE / 'results'
    _, panel = symbols()
    calendar = load('SPY', '2009-01-01').close.dropna().index
    original = pd.read_csv(SAMPLE, parse_dates=['end_date']).set_index(['ticker', 'end_date']).sort_index()
    archived = pd.read_csv(out/'archived_predictions_next_day.csv', parse_dates=['end_date','next_date']).rename(columns={'next_date':'target_date'})
    pd.testing.assert_frame_equal(original, archived.set_index(['ticker','end_date']).sort_index().loc[original.index, original.columns], check_exact=False)
    check_labels(archived, calendar, panel)
    cols = {'cnn_images_p_up':'original_cnn','lgbm_numeric_p_up':'original_lightgbm','logreg_numeric_p_up':'original_logreg'}
    check_scores(archived.rename(columns=cols).assign(always_up=1.), json.loads((out/'archived_scores.json').read_text())['methods'])
    daily = pd.read_csv(out/'daily_panel_predictions.csv.gz', parse_dates=['end_date', 'target_date'])
    summary = json.loads((out/'daily_panel.json').read_text())
    assert set(daily.ticker) == set(summary['cohort']) - set(summary['unavailable'])
    assert len(daily) == summary['splits']['test']['n'] and daily.end_date.nunique() == summary['test_dates']
    check_labels(daily, calendar, panel)
    check_scores(daily, summary['metrics'])
    for key, other in [('cnn_minus_always_up', 'always_up'), ('cnn_minus_lightgbm', 'lightgbm')]:
        delta = 100 * (summary['metrics']['resnet18_CVI']['accuracy'] - summary['metrics'][other]['accuracy'])
        assert abs(delta - summary[key]['difference_pp']) < 1e-10
    print('Passed: saved forecast identity, unique stock/dates, next exchange-session labels, direction calls, accuracy and AUC for both tests.')


if __name__ == '__main__':
    main()
