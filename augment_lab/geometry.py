"""Fixed-pixel HUD layout. All returned rectangles are half-open in input pixels."""
from dataclasses import dataclass
import numpy as np

from autotrader.component_rows import headers

CENTERS = (354, 656, 958, 1260)
FIVE_CENTERS = (217, 519, 821, 1123, 1425)
TOP, BOTTOM, WIDTH = 281, 848, 246
Box = tuple[int, int, int, int]


def _coins(a):
    r, g, b = a.transpose(2, 0, 1)
    return (r > 184) & (g > 138) & (g.astype('i2') - b > 59) & (b < 150)


def layout(a):
    """The extra offer re-centres the whole shop, not the inventory or balance."""
    h, w = a.shape[:2]
    if 1908 <= w <= 1920 and 1078 <= h <= 1080:
        for centers in (FIVE_CENTERS, CENTERS):
            # A single-part offer such as Aghanim's Shard has no total.
            # Other prices and the row of pin buttons still establish the grid.
            coins = sum(_coins(a[251:269, x+40:x+68]).sum() >= 65 for x in centers)
            if coins == len(centers):
                return centers, (0, 0)
            if coins >= len(centers)-1 and all(
                    (a[148:169, x-10:x+11, 1] > 140).sum() >= 15 for x in centers):
                return centers, (0, 0)
        raise ValueError('Не виден полный ряд цен лавки.')
    dx, dy = origin(a)
    # The crop ruler uses the first four coin stacks as anchor.
    last = dx + CENTERS[-1] + 302
    if last+123 <= w and _coins(a[dy+251:dy+269,last+40:last+68]).sum() >= 65:
        return FIVE_CENTERS, (dx + CENTERS[0]-FIVE_CENTERS[0], dy)
    return CENTERS, (dx, dy)


def origin(a):
    """Check all four coin stacks even on full frames. Recover offsets on crops."""
    height, width = a.shape[:2]
    if width < 1152 or height < 250:
        raise ValueError('Кадр слишком мал для четырёх столбцов.')
    if 1908 <= width <= 1920 and 1078 <= height <= 1080:
        if all(_coins(a[251:269, x+40:x+68]).sum() >= 65 for x in CENTERS):
            return 0, 0
    m = _coins(a[:min(320, height)])
    hits = m[:, :-906] & m[:, 302:-604] & m[:, 604:-302] & m[:, 906:]
    for y in np.flatnonzero(hits.sum(1) > 4):
        y = int(y)
        band = hits[y:y+14].any(0)
        edges = np.flatnonzero(np.diff(np.r_[False, band, False])).reshape(-1, 2)
        for left, right in edges:
            if 18 <= right-left <= 24 and hits[y:y+14, left:right].sum() >= 65:
                dx, dy = int(left) - 397, y - 254
                if 231 + dx >= 0 and 1383 + dx <= width:
                    return dx, dy
    raise ValueError('Не видны четыре цены лавки. Нужен масштаб интерфейса 1920×1080.')


def body_color(z, owned):
    # This strip is to the LEFT of the text and far from price/discount badges.
    if len(z) < 22:
        return None
    r, g, b = z[5:22, 3:7].mean((0, 1))
    if g-max(r, b) > (3 if owned else 8):
        return 'common', 1
    if b-r > (9 if owned else 19) and b-g > (5 if owned else 10) and g-r > 5:
        return 'uncommon', 2
    if r-g > 16 and b-g > 12:
        return 'rare', 0
    if min(r, g)-b > 14:
        return 'legendary', 0
    if r-g > 18 and r-b > 18:
        return 'eldritch', 0
    return None


def footer(z, channel, owned):
    """The 22 px rarity stripe has a central glow. Its y varies with line wraps."""
    if len(z) < 80:
        return None
    t = z[55:190, :, channel]
    left = t[:, 8:22:2].mean(1)
    mid = t[:, 152:165:2].mean(1)
    right = t[:, 221:236:2].mean(1)
    hits = np.minimum(mid-left, mid-right) > (3 if owned else 9)
    votes = np.convolve(hits.astype('i'), np.ones(22, dtype='i'), 'valid')
    if votes.max(initial=0) < 14:
        return None
    return int(votes.argmax())+55


@dataclass(frozen=True)
class Patch:
    row: int
    top: int
    owned: bool
    start: int
    end: int
    rarity: str
    penalty: bool = False
    partial: bool = False


def locate(c, components=None):
    """Report each visible header once, including plain rows and owned parts."""
    limit = row = 0
    for top, owned in headers(c):
        if top < limit:
            continue
        row += 1
        if components is not None:
            components.append((row, top, owned))
        start = top+52
        z = c[start:]
        color = body_color(z, owned)
        if not color:
            limit = top+60
            continue
        rarity, channel = color
        j = footer(z, channel, owned)
        if j is None:
            yield Patch(row, top, owned, start, min(len(c), start+155), rarity, partial=True)
            limit = start+55
            continue
        end = start+j
        limit = end+22
        yield Patch(row, top, owned, start, end, rarity)
        if rarity != 'eldritch' and len(c) >= limit+23:
            r, g, b = c[limit+4:limit+23, 3:7].mean((0, 1))
            if r-g > 23 and r-b > 21:
                yield Patch(row, top, owned, limit, min(len(c), limit+27), 'eldritch', True)
                limit += 27
