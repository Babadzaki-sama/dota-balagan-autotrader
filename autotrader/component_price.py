"""Price OCR shared by the component tester and the Shard purchase guard."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask.any(0), False])).reshape(-1, 2)


def normalize(digit, size):
    img = Image.fromarray(digit.astype('uint8'))
    box = img.getbbox()
    if not box:
        return None
    img = img.crop(box).resize(size, Image.Resampling.BILINEAR)
    a = np.asarray(img, dtype='f')
    return a / max(1., a.max())


def _price_glyphs(strip):
    r,g,b = strip.astype('i2').transpose(2,0,1)
    gold = (r>170) & (g>125) & (g-b>45) & (r-b>80)
    red = (r>160) & (r-g>95) & (r-b>85)
    coins = [(i,j) for i,j in runs(gold) if 17<=j-i<=24]
    if len(coins) != 1:
        return []
    end = coins[0][0]
    # Chroma subsampling in WebP darkens red digits. Use luminance there,
    # but keep the strict mask for the red up-arrow before a yellow price.
    if end >= 14 and gold[:,end-14:end].sum() < 5:
        red = (r+2*g > 260) & (r-g > 55) & (r-b > 55) & (g < 115)
    mask = (gold | red)[:, :end]
    glyphs = []
    for l,h in runs(mask)[::-1]:
        digit = mask[:,l:h]
        rows = np.flatnonzero(digit.any(1))
        height = rows[-1]-rows[0]+1
        if glyphs and height <= 8 and red[:,l:h].sum() > 20:
            break
        if (glyphs and end-h>(9 if len(glyphs)==3 else 5)) or (not glyphs and not 3<=end-h<=9):
            return []
        if not 9<=height<=13 or not 3<=h-l<=9:
            return []
        glyphs.append(normalize(digit*255,(10,14)))
        end = l
    return glyphs[::-1] if 1<=len(glyphs)<=5 else []


@lru_cache(maxsize=1)
def references():
    with np.load(Path(__file__).resolve().parents[1] / 'data' / 'price_patterns.npz', allow_pickle=False) as db:
        return dict(db)


def recognize(digit, family):
    if digit is None:
        return None
    data = references()
    labels = data[family+'_digits']
    dist = np.abs(data[family]-digit).mean(axis=(1,2))
    idx = dist.argmin()
    limit = .19 if family=='price' else .235
    if dist[idx] > limit or dist[labels!=labels[idx]].min() < dist[idx]+.012:
        return None
    return int(labels[idx])


def current_price(header):
    if header.shape[0] < 43:
        return None
    strip = header[21:44,67:215]
    return _cached_price(strip.shape, np.ascontiguousarray(strip).tobytes())


@lru_cache(maxsize=64)
def _cached_price(shape, data):
    # Shard and component prices include red digits and discount arrows.
    strip = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    values = [recognize(d,'price') for d in _price_glyphs(strip)]
    if not values or None in values or (len(values)>1 and values[0]==0):
        return None
    return int(''.join(map(str,values)))
