"""Pure recognition. No keyboard, mouse or game client dependencies."""
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np
from PIL import Image

from .geometry import BOTTOM, TOP, WIDTH, Box, locate, layout
from .prices import Component, read_component
from .recognition import Recognizer, LOCAL


@dataclass(frozen=True)
class Augment:
    column: int
    row: int
    owned: bool
    attached_penalty: bool
    rarity: str
    title: str
    augment_id: str
    method: str
    similarity: float
    header_box: Box
    box: Box


@dataclass(frozen=True)
class Scan:
    offset: tuple[int, int]
    hero: str | None
    augments: tuple[Augment, ...]
    cached_columns: int
    elapsed_ms: float
    stable: bool | None = None
    column_count: int = 4
    components: tuple[Component, ...] = ()

    def signature(self):
        return (self.hero, self.column_count, self.offset, tuple(
            (a.column, a.row, a.owned, a.attached_penalty, a.rarity,
             a.title, a.augment_id, a.method == 'partial', a.header_box[1]//5)
            for a in self.augments), self.components)


class AugmentScanner:
    """One instance per screen stream. Input is a PIL image or RGB uint8 array."""
    def __init__(self, examples=LOCAL):
        self.recognizer = Recognizer(examples)
        self.catalog = self.recognizer.catalog
        self.cache = {}

    def scan(self, image, hero=None):
        start = perf_counter()
        if hero is not None and hero not in self.catalog.heroes:
            raise ValueError('Неизвестный герой')
        if isinstance(image, Image.Image) and image.mode != 'RGB':
            image = image.convert('RGB')
        a = np.asarray(image)
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError('Ожидается цветное изображение RGB.')
        centers, (dx, dy) = layout(a)
        top = TOP+dy
        results = []
        components = []
        cached = 0
        for index, center in enumerate(centers, start=1):
            left = center + dx - WIDTH//2
            c = a[top:BOTTOM+dy, left:left+WIDTH]
            strip = a[max(0,top-16):BOTTOM+dy, left:left+WIDTH]
            key = (left, top, hero)
            old = self.cache.get(index)
            if old and old[0] == key and np.array_equal(strip, old[1]):
                results.extend(old[2])
                components.extend(old[3])
                cached += 1
                continue
            cards, headers = [], []
            for p in locate(c, headers):
                if p.partial:
                    title, code, score, how = '', '', 0., 'partial'
                else:
                    title, code, score, how = self.recognizer.read(c[p.start:p.end], p.rarity, hero)
                end = p.end if p.penalty or p.partial else min(len(c), p.end+22)
                cards.append(Augment(index, p.row, p.owned, p.penalty, p.rarity, title, code,
                                     how, score, (left, top+p.top, left+WIDTH, top+p.top+46),
                                     (left, top+p.start, left+WIDTH, top+end)))
            results.extend(cards)
            parts = tuple(read_component(a, index, row, left, top+y, owned)
                          for row, y, owned in headers)
            components.extend(parts)
            self.cache[index] = (key, strip.copy(), tuple(cards), parts)
        return Scan((dx, dy), hero, tuple(results), cached, round((perf_counter()-start)*1000, 2),
                    column_count=len(centers), components=tuple(components))

    def compare(self, first, second):
        """Mark changed readings explicitly, without suppressing diagnostic output."""
        return replace(second, stable=(first.signature() == second.signature()))

    def learn(self, image, card, key):
        if card.method == 'partial':
            raise ValueError('Нельзя запоминать обрезанную карточку.')
        x, y, right, bottom = card.box
        if not card.attached_penalty:
            bottom -= 22
        z = np.asarray(image)[y:bottom, x:right]
        path = self.recognizer.learn(z, card.rarity == 'eldritch', key)
        self.cache.clear()
        return path

    def export(self, result):
        data = asdict(result)
        for item in data['augments']:
            item['reference_values'] = self.catalog.values(item['augment_id'], item['rarity'])
        return data
