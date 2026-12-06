import numpy as np

UP = np.array([38, 166, 91], np.float32)
DOWN = np.array([220, 50, 47], np.float32)
MA_COLORS = {5: (31, 119, 255), 20: (255, 140, 0), 60: (255, 140, 0), 120: (148, 0, 211)}
BB_COLOR = np.array([128, 128, 128], np.float32)


def _draw_line(img, xs, ys, color, thick=2):
    H, W, _ = img.shape
    n = max(2, int(abs(xs[-1] - xs[0]) * 3))
    t = np.linspace(0, len(xs) - 1, n)
    x = np.interp(t, np.arange(len(xs)), xs)
    y = np.interp(t, np.arange(len(ys)), ys)
    ok = np.isfinite(y)
    x, y = x[ok].astype(int), y[ok].astype(int)
    for d in range(thick):
        yy = np.clip(y + d, 0, H - 1)
        xx = np.clip(x, 0, W - 1)
        img[yy, xx] = color


def render_chart(o, h, l, c, v=None, size=224, volume=True, ma=None, bb=None,
                 vol_frac=0.22, gap=4):
    N = len(c)
    img = np.full((size, size, 3), 255, np.float32)
    ph = size if not volume else int(round(size * (1 - vol_frac))) - gap
    lo, hi = np.nanmin(l), np.nanmax(h)
    extra = []
    if ma:
        extra += [a for a in ma.values()]
    if bb is not None:
        extra += list(bb)
    for a in extra:
        if np.isfinite(a).any():
            lo, hi = min(lo, np.nanmin(a)), max(hi, np.nanmax(a))
    pad = (hi - lo) * 0.04 + 1e-9
    lo, hi = lo - pad, hi + pad

    def py(p):
        return (hi - p) / (hi - lo) * (ph - 1)

    cw = size / N
    xc = (np.arange(N) + 0.5) * cw
    bw = max(1.0, cw * 0.7)
    ww = 1 if cw < 8 else 2

    if bb is not None:
        up_, lo_ = bb
        cols = np.arange(size)
        u = np.interp(cols, xc, py(up_))
        d = np.interp(cols, xc, py(lo_))
        for x in cols:
            if np.isfinite(u[x]) and np.isfinite(d[x]):
                a, b = int(max(0, u[x])), int(min(ph - 1, d[x])) + 1
                img[a:b, x] = img[a:b, x] * 0.85 + BB_COLOR * 0.15

    for i in range(N):
        col = UP if c[i] >= o[i] else DOWN
        x0 = int(round(xc[i] - bw / 2)); x1 = max(x0 + 1, int(round(xc[i] + bw / 2)))
        xm = int(xc[i]) - ww // 2
        yh, yl = int(py(h[i])), int(py(l[i]))
        img[yh:yl + 1, xm:xm + ww] = col
        yt, yb = sorted((int(py(o[i])), int(py(c[i]))))
        img[yt:max(yb, yt + 1) + 1, x0:x1] = col

    if ma:
        for p, a in ma.items():
            _draw_line(img, xc, py(a), np.array(MA_COLORS.get(p, (0, 0, 0)), np.float32))

    if volume and v is not None:
        top = ph + gap
        vh = size - top
        vmax = np.nanmax(v) + 1e-9
        for i in range(N):
            col = UP if c[i] >= o[i] else DOWN
            hgt = int(round(v[i] / vmax * (vh - 1)))
            x0 = int(round(xc[i] - bw / 2)); x1 = max(x0 + 1, int(round(xc[i] + bw / 2)))
            img[size - hgt:size, x0:x1] = col * 0.6 + 255 * 0.4
    return img.astype(np.uint8)


def moving_average(x, n):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def rolling_std(x, n):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        w = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1:] = w.std(axis=1, ddof=1)
    return out
