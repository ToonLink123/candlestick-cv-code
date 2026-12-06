import argparse
import csv
import gzip
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SAMPLE = ROOT / 'final_report/samples/test_predictions_sample.csv'
SEED = 5554
END = '2026-03-17'
CACHE = Path(os.environ.get('NEXT_DAY_CACHE', str(Path(os.environ.get('EMPRYO_TMP', str(HERE))) / 'daily_quotes')))


def symbols():
    with SAMPLE.open() as f:
        names = sorted({r['ticker'] for r in csv.DictReader(f)})
    panel = sorted(random.Random(SEED).sample(names, 32))
    return names, panel


def cache_file(ticker, start):
    if not re.fullmatch(r'[A-Z0-9.^-]+', ticker):
        raise ValueError('Unexpected symbol: ' + ticker)
    return CACHE / ('%s_%s_%s.json.gz' % (ticker, start, END))


def epoch(day):
    return int(datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())


lock = threading.Lock()
next_request = 0.0


def throttle(delay=0.25):
    global next_request
    with lock:
        now = time.monotonic()
        when = max(now, next_request)
        next_request = when + delay
    if when > now:
        time.sleep(when - now)


def download(args):
    global next_request
    ticker, start = args
    path = cache_file(ticker, start)
    if path.is_file():
        return ticker, 'cached'
    query = urlencode(dict(period1=epoch(start), period2=epoch(END), interval='1d', includeAdjustedClose='true'))
    url = 'https://query1.finance.yahoo.com/v8/finance/chart/' + quote(ticker) + '?' + query
    for attempt in range(3):
        try:
            throttle()
            req = Request(url, headers={'User-Agent': 'Mozilla/5.0 (compatible; CandlestickCourseStudy/1.0)'})
            with urlopen(req, timeout=20) as resp:
                chart = json.load(resp)['chart']
            result = chart['result'][0]
            if chart['error'] or result['meta']['symbol'].upper() != ticker or not result.get('timestamp'):
                raise ValueError('Unexpected chart response')
            if not result['indicators'].get('adjclose'):
                raise ValueError('No adjusted close')
            temp = path.with_suffix('.tmp')
            with gzip.open(str(temp), 'wt', encoding='utf-8') as f:
                json.dump(result, f, separators=(',', ':'))
            temp.replace(path)
            return ticker, 'ok'
        except HTTPError as err:
            if err.code == 429:
                with lock:
                    next_request = max(next_request, time.monotonic() + max(10, int(err.headers.get('Retry-After') or '10')))
            elif err.code < 500:
                return ticker, 'HTTP %d' % err.code
            msg = str(err)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as err:
            msg = str(err)
        time.sleep(2 ** attempt)
    return ticker, msg


def load(ticker, start):
    import pandas as pd
    with gzip.open(str(cache_file(ticker, start)), 'rt', encoding='utf-8') as f:
        data = json.load(f)
    days = pd.to_datetime(data['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    df = pd.DataFrame(data['indicators']['quote'][0], index=days)
    if not df.index.is_unique:
        raise ValueError('Duplicate daily bar: ' + ticker)
    df['adj'] = data['indicators']['adjclose'][0]['adjclose']
    ratio = df.adj / df.close.where(df.close > 0)
    for name in ['open', 'high', 'low']:
        df[name] *= ratio
    df['close'] = df['adj']
    return df[['open', 'high', 'low', 'close', 'volume']].sort_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel-only', action='store_true')
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    names, panel = symbols()
    all_requested = [(s, '2009-01-01') for s in ['SPY'] + panel]
    if not a.panel_only:
        all_requested += [(s, '2022-05-01') for s in names if s not in panel]
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (s, status) in enumerate(pool.map(download, all_requested), 1):
            if status not in ('cached', 'ok'):
                failures[s] = status
            if i % 50 == 0:
                print('%d/%d symbols' % (i, len(all_requested)), flush=True)
    print('Fetched or cached: %d/%d; failures: %s' % (len(all_requested) - len(failures), len(all_requested), failures))
    if 'SPY' in failures:
        raise SystemExit('Missing reference trading calendar')


if __name__ == '__main__':
    main()
