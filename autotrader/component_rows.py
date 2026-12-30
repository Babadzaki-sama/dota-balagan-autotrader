"""Detect visible component headers in a 246 px shop strip."""
import numpy as np


def headers(c):
    """White item name above a price or an owned marker, with two dark icon edges."""
    t = c[:, 73:134]
    # A bright affordable card has a brown gradient. A dimmed owned row has
    # near-black background. Different cutoffs prevent JPEG/WebP false starts.
    threshold = np.where(c[:, 67:70, 1].mean(1) < 23, 40, 82)
    r, g, b = t.transpose(2, 0, 1)
    low = np.minimum(np.minimum(r, g), b)
    high = np.maximum(np.maximum(r, g), b)
    ink = ((low > threshold[:, None]) & (high-low < 40)).sum(1)
    starts = np.flatnonzero((ink >= 5) & np.r_[True, ink[:-1] < 5])
    edge = c[:, 3:59:3, 1].mean(1)
    last = -60
    for y in starts.tolist():
        if y < 8 or y+35 > len(c) or y-8 < last+59 or ink[y:y+12].sum() < 75:
            continue
        r, g, b = c[y+14:y+35, 68:165].astype('i2').transpose(2, 0, 1)
        owned = ((g > 25) & (r < 16) & (b < 15) & (g-r > 20)).sum() > 53
        gold = ((r > 123) & (g > 87) & (g-b > 41)).sum() > 57
        costly = ((r > 123) & (r-g > 91)).sum() > 70
        if not (owned or gold or costly):
            continue
        rows = np.arange(max(0, y-13), min(len(c)-45, y-4))
        if not rows.size:
            continue
        score = edge[rows] + edge[rows+45]
        if score.min() > 43:
            continue
        last = max(0, y-10) if owned else int(rows[score.argmin()])
        yield last, bool(owned)
