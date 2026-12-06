import os
import numpy as np

ROOT = os.environ.get('PROJ_ROOT', '/workspace')
SP500_DIR = os.path.join(ROOT, 'sp500', 'data')
CACHE = os.path.join(ROOT, 'cache')
PRICES = os.path.join(ROOT, 'prices')
OUT = os.path.join(ROOT, 'results')
for _d in (CACHE, PRICES, OUT):
    os.makedirs(_d, exist_ok=True)

TRAIN_END = '2021-07-01'
VAL_END = '2022-12-21'
TEST_START = '2023-01-01'

CLASS6 = ['down_3plus', 'down_2_3', 'down_1_2', 'up_1_2', 'up_2_3', 'up_3plus']
HORIZON = 5


def split_of(end_date):
    d = np.asarray(end_date).astype(str)
    s = np.full(len(d), 'gap', dtype=object)
    s[d < TRAIN_END] = 'train'
    s[(d >= TRAIN_END) & (d < VAL_END)] = 'val'
    s[d >= TEST_START] = 'test'
    return s


def class6(pct):
    pct = np.asarray(pct, float)
    lab = np.full(len(pct), -1)
    lab[pct < -3] = 0
    lab[(pct >= -3) & (pct < -2)] = 1
    lab[(pct >= -2) & (pct < -1)] = 2
    lab[(pct > 1) & (pct <= 2)] = 3
    lab[(pct > 2) & (pct <= 3)] = 4
    lab[pct > 3] = 5
    return lab
