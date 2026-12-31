"""Pixel recognition for the 1080p Russian HUD. All coordinates are client-local."""
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import suggestion
from .shop import Offer, SHARD
from .component_price import current_price
from .component_rows import headers
from .titles import match_title, templates

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ROOT / ".dev" / "assets" / "screens"
ZONES = ROOT / ".dev" / "assets" / "zones"
CENTERS = (354, 656, 958, 1260)
HUD = json.loads((ROOT / "data/hud.json").read_text(encoding="utf-8"))
PERSONAL = ROOT / ".local" / "icons.json"

with np.load(ROOT / "data/hud_templates.npz", allow_pickle=False) as data:
    HUD_TEMPLATES = dict(data)
with np.load(ROOT / "data/component_features.npz", allow_pickle=False) as data:
    SHARD_ICON = data["shard"].astype("f")

_PIN_SHAPES = tuple(np.roll(HUD_TEMPLATES["pin"], shift, axis=1) for shift in (0, -1, 1))
_DIGITS = HUD_TEMPLATES["digits"]
_OTHER_DIGITS = _DIGITS[:, None] != _DIGITS[None, :]
_OWNED = HUD_TEMPLATES["owned"]
_OWNED_INK = int(_OWNED.sum())
_OWNED_ERROR_LIMIT = 85


def sample(tag):
    return next((ZONES if tag.startswith("lock") else SCREENS).glob(f"*{tag}.png"))


def pixels(image):
    if isinstance(image, np.ndarray):
        return image
    return np.asarray(image if image.mode == "RGB" else image.convert("RGB"))


def gold_mask(a):
    r, g, b = a.transpose(2, 0, 1)
    return (r > 190) & (g > 140) & (b < 145) & (g.astype('i2') - b > 65)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask.any(0), False])).reshape(-1, 2)


def origin(a):
    if 1908 <= a.shape[1] <= 1920 and 1078 <= len(a) <= 1080:
        return 0, 0
    # Four coin stacks form a horizontal ruler on cropped screenshots.
    m = gold_mask(a[135:280])
    for y in range(len(m) - 14):
        coins = [x for x, end in runs(m[y:y+14]) if 20 <= end-x <= 23]
        for x in coins:
            if all(any(abs(z-x-d) <= 2 for z in coins) for d in (302,604,906)):
                rows = np.flatnonzero(m[:, x:x+22].sum(1) > 4)
                if len(rows):
                    return int(x-397), int(rows[0]+135-254)
    raise ValueError("Не найдены четыре столбца лавки. Нужен масштаб интерфейса 1080p.")


def _glyph_masks(mask, balance):
    spans = runs(mask)
    coins = [i for i,(left,right) in enumerate(spans)
             if (26 <= right-left <= 36 if balance else 19 <= right-left <= 24)]
    if len(coins) != 1:
        return []
    parts = spans[coins[0]+1:] if balance else spans[:coins[0]]
    if not 1 <= len(parts) <= 5:
        return []
    result = []
    for left, right in parts:
        digit = mask[:, left:right]
        rows = np.flatnonzero(digit.any(1))
        height = rows[-1]-rows[0]+1
        if not (14 <= height <= 21 if balance else 10 <= height <= 15):
            return []
        result.append(digit[rows[0]:rows[-1]+1])
    return result


@lru_cache(maxsize=256)
def _read_digit(shape, data):
    """Unchanged glyphs also recur in prices we have never seen before."""
    crop = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    glyph = np.asarray(Image.fromarray(crop * 255).resize((12,18)), dtype=np.float32) / 255
    errors = np.abs(HUD_TEMPLATES["templates"] - glyph).mean((1,2))
    i = errors.argmin()
    if errors[i] > .225 or errors[_OTHER_DIGITS[i]].min() < errors[i] + .012:
        return None
    return _DIGITS[i]


@lru_cache(maxsize=256)
def _read_number(shape, packed, balance):
    # Cache the exact mask, including coin position. Price and balance have
    # different rules; a missing or unreadable value never inherits a past price.
    height, width = shape
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=height*width).reshape(shape)
    chars = []
    for crop in _glyph_masks(mask, balance):
        char = _read_digit(crop.shape, crop.tobytes())
        if char is None:
            return None
        chars.append(char)
    return int("".join(chars)) if chars else None


def price_area(a, x, y):
    return gold_mask(a[y+252:y+268, x-30:x+76])


def money_area(a, dx, dy):
    return gold_mask(a[dy+875:dy+902, dx+710:dx+905])


def icon(a, x, dy):
    crop = a[dy+187:dy+236, x-35:x+35]
    return np.asarray(Image.fromarray(crop).resize((16,12)), dtype=np.float32)


def shard_price(a, x, dy):
    """Shard has no 'Total' line. Both icons and its only price must agree."""
    header = a[dy+291:dy+337, x-123:x+123]
    if header.shape != (46,246,3):
        return None
    tile = np.asarray(Image.fromarray(header[:,:63]).resize((16,12)), dtype="f")
    if np.abs(tile-SHARD_ICON).mean() > 19 or np.abs(icon(a,x,dy)-SHARD_ICON).mean() > 27:
        return None
    return current_price(header)


def owned_text(crop):
    r,g,b = crop.transpose(2,0,1)
    return (r < 9) & (g >= 32) & (g <= 56) & (b < 11)


@lru_cache(maxsize=64)
def _owned_matches(shape, packed):
    """Count exact binary template hits. Faded colour checks still use the live image."""
    height, width = shape
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=height*width).reshape(shape)
    h, w = _OWNED.shape
    # A window cannot match if even the full row band has too little ink.
    # At most h*(width-w) extra pixels can lie outside the template.
    sums = np.empty(height + 1, dtype=np.int32)
    sums[0] = 0
    np.cumsum(mask.sum(axis=1), out=sums[1:])
    excess = sums[h:] - sums[:-h] - _OWNED_INK
    rows = np.flatnonzero((excess > -_OWNED_ERROR_LIMIT) &
                          (excess < _OWNED_ERROR_LIMIT + h*(width-w)))
    if not rows.size:
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(mask, _OWNED.shape)
    errors = (windows[rows] != _OWNED).sum(axis=(2,3))
    hits = rows[(errors < _OWNED_ERROR_LIMIT).any(axis=1)]
    return 1 + int((np.diff(hits) > 12).sum()) if hits.size else 0


def recipe_panel(cards):
    """Find the centred 52 × 38 parchment frame, distinct from left-hand part icons."""
    # A four-digit price moves the icon left. Look for its two black horizontal
    # edges and side rails, never for yellow text alone (discounts and augments).
    strip = cards[:,48:172]
    if strip.shape[0] < 38 or strip.shape[1] < 52:
        return None
    dark = (strip[:,:,0]<6) & (strip[:,:,1]<6) & (strip[:,:,2]<6)
    edges = dark[:-37] & dark[37:]
    rows = np.flatnonzero(edges.sum(1) >= 50)
    for y in rows[::-1]:
        widths = np.convolve(edges[y].astype(int),np.ones(52,dtype=int),"valid")
        for x in np.flatnonzero(widths >= 50):
            area = strip[y:y+38,x:x+52]
            if dark[y:y+38,[x,x+51]].sum() < 70:
                continue
            r,g,b = area.astype('i2').transpose(2,0,1)
            if ((r>18)&(r>g+5)&(g>b+3)).sum() > 220:
                return int(y),area[1:-1,1:-1]
    return None


def recipe_signature(rgb):
    return _signature(rgb.shape, np.ascontiguousarray(rgb).tobytes())


@lru_cache(maxsize=128)
def _signature(shape, data):
    # The backpack desaturates items and the shop dims unavailable scrolls.
    rgb = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    gray = Image.fromarray(rgb).convert("L").resize((24,16))
    v = np.asarray(gray,dtype=np.float32)[1:-1,2:-2].copy()
    v -= v.mean()
    v /= max(1,float(np.linalg.norm(v)))
    v.setflags(write=False)
    return v


def matching_scroll(a, patch, occupied, dx):
    """Compare the actual picture printed on the scroll, not just its brown colour."""
    from .inventory import BACKPACK, STASH, slot_point
    target = recipe_signature(patch)
    for i in occupied:
        x,y = slot_point(i,dx)
        w,h = (19,14) if i in STASH else (30,15) if i in BACKPACK else (30,22)
        tile = a[y-h:y+h,x-w:x+w]
        if float((recipe_signature(tile)*target).sum()) >= .87:
            return i
    return None


def pin_state(a, x, dy):
    """White tack on lavender = pinned. Only a visible gold tack allows buying."""
    patch = a[dy+148:dy+169,x-10:x+11]
    if patch.shape != (21,21,3):
        return None
    r,g,b = patch.astype("i2").transpose(2,0,1)
    # Relics also glow purple, but keep the gold tack when not pinned.
    lavender = (b > 145) & (b-g > 40) & (g > 85)
    if lavender.sum() >= 120 and (patch.min(2) > 190).sum() >= 30:
        return True
    # WebP softens gold on purple relics. Check its silhouette as well.
    gold = (r > 175) & (g > 150) & (r-b > 10)
    if gold.sum() >= 15 and lavender.sum() < 120:
        shape = g > 150
        if any((shape != template).sum() < 42 for template in _PIN_SHAPES):
            return False
    return None


@dataclass(frozen=True)
class Reading:
    offers: tuple
    gold: int | None
    offset: tuple
    recipe_icons: tuple = field(default=(),compare=False,repr=False)


class Reader:
    def __init__(self):
        templates()
        self.labels = HUD_TEMPLATES["labels"].tolist()
        self.icons = list(HUD_TEMPLATES["icons"])
        self.personal = json.loads(PERSONAL.read_text(encoding="utf-8")) if PERSONAL.exists() else {}
        for name, patch in {**HUD["icons"], **self.personal}.items():
            self.labels.append(name)
            self.icons.append(np.array(patch,dtype=np.float32))
        self.icons = np.stack(self.icons)
        # Ship the same 16 x 12 matching features used on the development machine.
        # A local icon cache can still override or extend the bundled set.
        with np.load(ROOT/"data/icon_features.npz",allow_pickle=False) as data:
            features = dict(zip(data["names"].tolist(),data["features"],strict=True))
        index = json.loads((ROOT/"data/icon_index.json").read_text("utf8"))
        for group in ("shop","antiques","intermediates"):
            for name, entry in index[group].items():
                path = ROOT/".local"/"item_icons"/entry["file"]
                if path.is_file() and suggestion(name)[0]:
                    with Image.open(path) as img:
                        features[name] = np.asarray(img.convert("RGB").resize((88,64)).crop((5,5,83,59)).resize((16,12)))
        self.game_labels = list(features)
        self.game_icons = np.asarray(list(features.values()),dtype=np.float32)
        self.owned_template = _OWNED.astype("f") - _OWNED.mean()
        self.owned_norm = np.linalg.norm(self.owned_template)

    def learn(self, image, index, name):
        a = pixels(image)
        dx, dy = origin(a)
        patch = icon(a, CENTERS[index]+dx, dy)
        if not suggestion(name)[0] or patch.std() < 12 or self.identify(patch):
            raise ValueError("Нужна неизвестная иконка и однозначная сборка")
        self.personal[name] = patch.astype(int).tolist()
        PERSONAL.parent.mkdir(exist_ok=True)
        temp = PERSONAL.with_suffix(".tmp")
        temp.write_text(json.dumps(self.personal), encoding="utf-8")
        temp.replace(PERSONAL)
        self.labels.append(name)
        self.icons = np.concatenate([self.icons,patch[None]])

    def owned_count(self, cards, left=75, right=155):
        # Compare the dark green «Есть у вас» label, avoiding green augment banners.
        if cards.shape[0] < 12 or cards.shape[1] < 155:
            return 0
        strip = owned_text(cards[:, left:right])
        count = 0
        ink = strip.sum()
        if ink >= 80:
            count = _owned_matches(strip.shape, np.packbits(strip).tobytes())
        if count or ink < 24 or left != 75 or cards.shape[1] < 255:
            return count
        # With faded labels the binary green mask loses strokes. Require both
        # a dim component header and the same lettering in the green channel.
        template = self.owned_template
        for y, owned in headers(cards[:,9:255]):
            if not owned:
                continue
            area = cards[y+20:y+43,left:right,1].astype("f")
            views = np.lib.stride_tricks.sliding_window_view(area,template.shape)
            v = views - views.mean((2,3),keepdims=True)
            scores = (v*template).sum((2,3)) / np.maximum(1, np.linalg.norm(v,axis=(2,3))*self.owned_norm)
            count += int(scores.max() >= .70)
        return count

    def number(self, mask, balance=False):
        return _read_number(mask.shape, np.packbits(mask).tobytes(), balance)

    def offer_price(self, a, x, dy):
        price = self.number(price_area(a, x, dy))
        if price is not None:
            return price
        # Faded text may lose strokes under the normal gold threshold.
        # Both masks must independently yield the same complete digit string.
        r,g,b = a[dy+252:dy+268,x-30:x+76].astype("i2").transpose(2,0,1)
        base = (g > 120) & (r-g > 10)
        first = self.number(base & (r > 180) & (g-b > 45))
        if first is not None and first == self.number(base & (r > 165) & (g-b > 35)):
            return first
        return None

    def identify(self, patch):
        errors = np.abs(self.icons - patch).mean((1,2,3))
        i = errors.argmin()
        if errors[i] < 16:
            return self.labels[i]
        if len(self.game_icons)>1:
            distances=np.abs(self.game_icons-patch).mean((1,2,3))
            first,second=np.argsort(distances)[:2]
            if distances[first]<19 and distances[second]-distances[first]>6:
                return self.game_labels[first]
        return ""

    def read(self, image):
        a = pixels(image)
        dx, dy = origin(a)
        if dx < -206 or dy < -110 or a.shape[1] < dx+1360:
            raise ValueError("Лавка обрезана")
        offers,scrolls = [],[]
        for cx in CENTERS:
            x = cx+dx
            name = self.identify(icon(a,x,dy))
            if not name:
                title, score, margin = match_title(a,x,dy)
                if score >= .58 and margin >= .18:
                    name = title
            price = self.offer_price(a,x,dy)
            if price is None or name == SHARD:
                value = shard_price(a, x, dy)
                if value is not None:
                    offers.append(Offer(SHARD, value, 1, pinned=pin_state(a,x,dy)))
                    scrolls.append(None)
                    continue
                if name == SHARD:
                    name = ""
            count, scroll = suggestion(name)
            cards = a[dy+288:dy+843, x-132:x+132]
            panel = recipe_panel(cards)
            scrolls.append(panel[1].copy() if panel else None)
            recipe_owned = False
            if panel is not None:
                y,_ = panel
                # The recipe row is separate from the physical components.
                row = cards[max(0,y-6):y+44]
                recipe_owned = bool(self.owned_count(row,0,264))
                cards = cards[:max(0,y-6)]
            owned = self.owned_count(cards)
            offers.append(Offer(name, price if price is not None else -1, count or 0,
                                owned=bool(owned), has_recipe=scroll, owned_count=owned,
                                pinned=pin_state(a,x,dy),recipe_owned=recipe_owned))
        if all(o.price < 0 for o in offers):
            raise ValueError("Лавка не видна или кадр пуст")
        gold = self.number(money_area(a,dx,dy),True)
        return Reading(tuple(offers),gold,(dx,dy),tuple(scrolls))
