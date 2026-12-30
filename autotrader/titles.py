"""Fallback for unseen icons: compare English shop headings with catalog names."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFont

from .catalog import BASE, SPECIAL, suggestion


def shape(mask):
    image = Image.fromarray(mask)
    box = image.getbbox()
    if box is None:
        return None
    image = image.crop(box)
    vector = np.asarray(image.resize((112,12),Image.Resampling.BILINEAR),dtype=np.float32).ravel()
    vector -= vector.mean()
    return image.width/image.height, vector / max(1,np.linalg.norm(vector))


@lru_cache(maxsize=1)
def templates():
    names, ratios, vectors = [], [], []
    for family in ("segoeuib.ttf","arialbd.ttf"):
        try:
            font = ImageFont.truetype(family,56)
        except OSError:
            continue
        for name in sorted(BASE.keys() | SPECIAL.keys()):
            if not suggestion(name)[0]:
                continue
            for tracking in (0,3):
                chars = [font.getmask(c) for c in name.upper()]
                widths = [font.getlength(c) for c in name.upper()]
                row = Image.new("L",(int(sum(widths))+tracking*len(chars)+32,90))
                x=8
                for ch,mask,width in zip(name.upper(),chars,widths):
                    if ch!=" ":
                        left,top,_,_=font.getbbox(ch)
                        row.paste(Image.frombytes("L",mask.size,bytes(mask)),(round(x)+left,top))
                    x+=width+tracking
                ratio,vector=shape(np.asarray(row))
                names.append(name)
                ratios.append(ratio)
                vectors.append(vector)
    return np.asarray(names),np.asarray(ratios),np.asarray(vectors)


def match_title(a,x,dy):
    panel=a[dy+120:dy+145,x-139:x+139]
    if not panel.size:
        return "",0,0
    ink=np.where((panel.min(2)>135)&(panel[:,:,2]>=panel[:,:,0]),panel.min(2),0)
    if np.count_nonzero(ink)<90:
        return "",0,0
    ratio,vector=shape(ink)
    names,ratios,vectors=templates()
    valid=np.abs(ratios/ratio-1)<.30
    if not valid.any():
        return "",0,0
    scores=np.einsum("ij,j->i",vectors,vector)
    scores[~valid]=-1
    best=scores.argmax()
    second=scores[names!=names[best]].max(initial=-1)
    return str(names[best]),float(scores[best]),float(scores[best]-second)
