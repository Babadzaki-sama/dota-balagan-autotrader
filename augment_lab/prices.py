"""Local component price and badge OCR. Never infer a discount from crossed-out prices."""
from dataclasses import dataclass

import numpy as np

from autotrader.component_price import current_price, normalize, recognize


@dataclass(frozen=True)
class Component:
    column: int
    row: int
    header_box: tuple[int, int, int, int]
    owned: bool
    current_price: int | None
    has_discount: bool
    discount_percent: int | None


def badge_digits(badge):
    if badge.shape[:2] != (21,80):
        return False, []
    r,g,b = badge.astype('i2').transpose(2,0,1)
    green = (g-r>20) & (g-b>15)
    if (green.sum(1)>30).sum()<6:
        return False, []
    ink = np.minimum(np.minimum(r,g),b)
    yy = np.flatnonzero((ink[:,4:51]>123).sum(1)>=12)
    if not len(yy) or yy[-1]-yy[0] not in (6,7,8):
        return True, []
    y=yy[0]
    white = ink[y:y+7]
    start = np.flatnonzero((white[:,:22]>126).sum(0)>=2)
    if not len(start) or not 6<=start[0]<=12:
        return True, []
    x=int(start[0])+44
    cut=np.clip((white[:,x:x+12].astype('f')-60)*1.5,0,255)
    return True, [normalize(cut[:,k:k+6], (6,7)) for k in (0,6)]


def discount(badge):
    present, glyphs = badge_digits(badge)
    digits = [recognize(g,'badge') for g in glyphs]
    if len(digits)!=2 or None in digits or digits[0]==0:
        return present, None
    return True, digits[0]*10+digits[1]


def read_component(a, column, row, x, y, owned):
    box = (x,y,x+246,y+46)
    value = None if owned else current_price(a[y:y+46,x:x+246])
    badge, percent = discount(a[max(0,y-16):y+5,x+165:x+245])
    return Component(column,row,box,owned,value,badge,percent)
