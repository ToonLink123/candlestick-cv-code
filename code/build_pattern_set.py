import os
import numpy as np
import pandas as pd
from common import CACHE
from patterns import PATTERNS
from rendered_data import build_samples

CAP = {'train': 6000, 'val': 600, 'test': 1500}


def pattern_set(seed=0):
    f = os.path.join(CACHE, 'pattern_set.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    s = build_samples()
    rng = np.random.RandomState(seed)
    parts = []
    for sp, cap in CAP.items():
        for k in range(len(PATTERNS)):
            d = s[(s.split == sp) & (s.pattern == k)]
            parts.append(d.iloc[rng.choice(len(d), min(cap, len(d)), replace=False)])
    out = pd.concat(parts)
    out.to_parquet(f)
    return out


if __name__ == '__main__':
    d = pattern_set()
    print(pd.crosstab(d.pattern.map(dict(enumerate(PATTERNS))), d.split))
