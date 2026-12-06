import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prices import HERE, SAMPLE, load, symbols


def score(y, prob):
    pred = np.asarray(prob) > 0.5
    y = np.asarray(y, dtype=bool)
    return dict(n=len(y), correct=int(np.sum(y == pred)), accuracy=float(np.mean(y == pred)),
                auc=float(roc_auc_score(y, prob)), predicted_up=float(pred.mean()))


def main():
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    _, panel = symbols()
    df = pd.read_csv(SAMPLE, parse_dates=['end_date'])
    assert not df.duplicated(['ticker', 'end_date']).any()
    sessions = load('SPY', '2009-01-01').close.dropna().index
    rows, unavailable = [], []
    for name, g in df.groupby('ticker'):
        try:
            close = load(name, '2009-01-01' if name in panel else '2022-05-01').close.reindex(sessions)
        except FileNotFoundError:
            unavailable.append(name)
            continue
        dates = g.end_date
        block = g.copy()
        block['next_date'] = pd.Series(sessions, index=sessions).shift(-1).reindex(dates).values
        block['r1_pct'] = (100 * (close.shift(-1) / close - 1)).reindex(dates).values
        block['r5_check_pct'] = (100 * (close.shift(-5) / close - 1)).reindex(dates).values
        rows.append(block)
    got = pd.concat(rows).dropna(subset=['r1_pct']).sort_values(['ticker', 'end_date'])
    got['next_up'] = (got.r1_pct > 0).astype(int)
    scores = {key: score(got.next_up, got[col]) for key, col in [('original_cnn', 'cnn_images_p_up'),
              ('original_lightgbm', 'lgbm_numeric_p_up'), ('original_logreg', 'logreg_numeric_p_up')]}
    scores['always_up'] = score(got.next_up, np.ones(len(got)))
    check = got.dropna(subset=['r5_check_pct'])
    result = {'experiment': 'Post-hoc next-session scoring of archived five-day forecasts, not one-day retraining.',
              'selection': 'Random subset of the original matched test rows. The publisher excludes absolute future five-day returns <=1%.',
              'target': 'Next exchange-session adjusted close > chart-end adjusted close. Flat counts as not up.',
              'forecast': 'Saved probabilities (four decimals); >0.5 calls up.',
              'saved_rows': len(df), 'scored_rows': len(got), 'symbols': int(got.ticker.nunique()),
              'end_dates': [d.date().isoformat() for d in [got.end_date.min(), got.end_date.max()]],
              'missing_symbols': unavailable, 'flat_rows': int((got.r1_pct == 0).sum()),
              'five_day_sign_check': [int(((check.r5_check_pct > 0) == check.actual_up).sum()), len(check)],
              'five_day_median_abs_error_pp': float((check.r5_check_pct - check.actual_5d_return_pct).abs().median()),
              'methods': scores}
    got.to_csv(out / 'archived_predictions_next_day.csv', index=False, date_format='%Y-%m-%d')
    (out / 'archived_scores.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
