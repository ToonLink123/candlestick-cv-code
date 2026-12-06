import numpy as np

PATTERNS = ['none', 'doji', 'hammer', 'shooting_star', 'bullish_engulfing',
            'bearish_engulfing', 'morning_star', 'evening_star']
BULLISH = {'hammer', 'bullish_engulfing', 'morning_star'}
BEARISH = {'shooting_star', 'bearish_engulfing', 'evening_star'}


def detect(o, h, l, c, trend_lookback=5):
    o, h, l, c = (np.asarray(a, float) for a in (o, h, l, c))
    N = len(c)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    bull = c > o
    bear = c < o
    avg_body = np.convolve(body, np.ones(10) / 10, mode='full')[:N]

    def sh(a, k):
        out = np.full_like(a, np.nan, dtype=float)
        out[k:] = a[:-k]
        return out

    c1 = sh(c, 1)
    down1 = c1 < sh(c, 1 + trend_lookback)
    up1 = c1 > sh(c, 1 + trend_lookback)
    c2 = sh(c, 2)
    down2 = c2 < sh(c, 2 + trend_lookback)
    up2 = c2 > sh(c, 2 + trend_lookback)

    lab = np.zeros(N, int)
    doji = body <= 0.1 * rng
    small_body = (body > 0.1 * rng) & (body <= 0.35 * rng)
    hammer = small_body & (lower >= 2 * body) & (upper <= 0.1 * rng) & down1
    star = small_body & (upper >= 2 * body) & (lower <= 0.1 * rng) & up1

    o1, c1_, b1 = sh(o, 1), sh(c, 1), sh(body, 1)
    bull_eng = bull & (sh(bear.astype(float), 1) == 1) & (o <= c1_) & (c >= o1) & (body > b1) \
        & (b1 > 0.3 * sh(avg_body, 1)) & down1
    bear_eng = bear & (sh(bull.astype(float), 1) == 1) & (o >= c1_) & (c <= o1) & (body > b1) \
        & (b1 > 0.3 * sh(avg_body, 1)) & up1

    o2, c2_, b2, rng2 = sh(o, 2), sh(c, 2), sh(body, 2), sh(rng, 2)
    long2 = (b2 > sh(avg_body, 2)) & (b2 > 0.5 * rng2)
    smallmid = b1 <= 0.3 * b2
    m_star = (sh(bear.astype(float), 2) == 1) & long2 & smallmid & (np.maximum(o1, c1_) <= c2_ + 0.1 * b2) \
        & bull & (c >= (o2 + c2_) / 2) & down2
    e_star = (sh(bull.astype(float), 2) == 1) & long2 & smallmid & (np.minimum(o1, c1_) >= c2_ - 0.1 * b2) \
        & bear & (c <= (o2 + c2_) / 2) & up2

    lab[doji] = PATTERNS.index('doji')
    lab[hammer] = PATTERNS.index('hammer')
    lab[star] = PATTERNS.index('shooting_star')
    lab[bull_eng] = PATTERNS.index('bullish_engulfing')
    lab[bear_eng] = PATTERNS.index('bearish_engulfing')
    lab[m_star] = PATTERNS.index('morning_star')
    lab[e_star] = PATTERNS.index('evening_star')
    lab[:12] = 0
    return lab
