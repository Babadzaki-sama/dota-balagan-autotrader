"""F7 planning. No input, captures, prices from the catalogue or assumptions about row order."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import numpy as np
from PIL import Image

from .catalog import BASE, SPECIAL, DATA, key
from .component_rows import headers
from .inventory import BACKPACK, STASH, purchase_slots, slot_point
from .vision import CENTERS, recipe_signature


# Count each parent once, even if a recipe repeats a part or has alternatives.
USES = defaultdict(set)
VARIANTS = defaultdict(list)
REQUIREMENTS = defaultdict(list)
for title, entry in {**BASE, **SPECIAL}.items():
    for recipe in entry["recipes"]:
        parent = key(title)
        parts = tuple(map(key, recipe["parts"]))
        if not parts:
            continue
        if not entry.get("inferred"):
            VARIANTS[parent].append(parts)
        REQUIREMENTS[parent].append(Counter(parts))
        for part in set(parts):
            USES[part].add(parent)


@dataclass(frozen=True)
class Row:
    name: str
    y: int
    owned: bool = False


@dataclass(frozen=True)
class Column:
    index: int
    parts: tuple
    rows: tuple

    @property
    def owned(self):
        return tuple(row.name for row in self.rows if row.owned)

    @property
    def missing(self):
        return Counter(self.parts) - Counter(self.owned)


@dataclass(frozen=True)
class Held:
    # A bulk purchase can arrive in any order. Unresolved slots carry *all*
    # possible names, so no safety decision relies on guessing that order.
    names: frozenset = frozenset()
    locked: bool = False
    scroll: str = ""


@dataclass(frozen=True)
class Plan:
    column: Column
    slots: tuple
    locks: tuple
    seeds: tuple
    priority: tuple


@lru_cache(maxsize=1)
def templates():
    with np.load(DATA / "component_features.npz", allow_pickle=False) as data:
        return dict(zip(data["names"].tolist(), data["features"].astype("f"), strict=True))


def identify(patch, names, threshold=.76):
    if patch.size == 0:
        return None
    image = Image.fromarray(patch).convert("L").resize((20, 14))
    v = np.asarray(image, dtype="f")[1:-1, 2:-2]
    v = v - v.mean()
    v /= max(1., np.linalg.norm(v))
    bank = templates()
    scores = sorted(((float((v * bank[n]).sum()), n) for n in names if n in bank), reverse=True)
    if scores and scores[0][0] >= threshold and (len(scores) == 1 or scores[0][0]-scores[1][0] > .10):
        return scores[0][1]
    return None


def read_column(a, index, offer):
    if offer.is_shard:
        return Column(index, (), ())
    variants = [p for p in VARIANTS.get(key(offer.name), ()) if not offer.parts or len(p) == offer.parts]
    if not variants or offer.has_recipe is None or offer.owned != bool(offer.owned_count):
        return None
    names = set().union(*variants)
    left = CENTERS[index] - 123
    strip = a[281:848, left:left+246]
    rows = []
    for y, owned in headers(strip):
        name = identify(strip[y:y+46, :63], names)
        if name:
            rows.append(Row(name, y+281+23, owned))
    # Missing rows below the fold are allowed only for an unambiguous recipe.
    visible = Counter(r.name for r in rows)
    matches = {tuple(sorted(p)) for p in variants if visible <= Counter(p)}
    if len(matches) != 1 or not rows or sum(r.owned for r in rows) != offer.owned_count:
        return None
    return Column(index, matches.pop(), tuple(rows))


def slot_tile(a, slot, dx):
    # Click coordinates and the visible icon centres are different.
    x, y = slot_point(slot, dx)
    if slot in STASH:
        x, y, w, h = x-1, y+2, 19, 14
    elif slot in BACKPACK:
        x, w, h = x-13, 30, 15
    else:
        x, y, w, h = x-13, y+3, 31, 23
    return a[y-h:y+h,x-w:x+w]


def received_scroll(a, slot, dx, patch):
    """Check just the newly occupied recipe slot using the delivery frame."""
    if patch is None:
        return False
    target = recipe_signature(patch)
    tile = slot_tile(a, slot, dx)
    if float((recipe_signature(tile)*target).sum()) >= .87:
        return True
    # Allow the nominal HUD centre as in the existing personal-recipe check.
    x,y = slot_point(slot,dx)
    h,w = tile.shape[0]//2, tile.shape[1]//2
    return float((recipe_signature(a[y-h:y+h,x-w:x+w])*target).sum()) >= .87


def assign_slots(a, dx, slots, missing):
    """Only compare icons when more than one part name is possible."""
    remaining = Counter(missing)
    if remaining.total() != len(slots):
        raise ValueError("Число новых частей расходится со сборкой")
    if len(remaining) == 1:
        return dict.fromkeys(slots, Held(frozenset(remaining)))
    result = {}
    for slot in slots:
        name = identify(slot_tile(a, slot, dx), set(missing), .82)
        if name and remaining[name]:
            result[slot] = Held(frozenset([name]))
            remaining[name] -= 1
    possible = frozenset(+remaining)
    for slot in slots:
        result.setdefault(slot, Held(possible))
    return result


def conflict(free, incoming, scrolls):
    """Only a matching Balagan scroll can combine parts, including free recipes."""
    if not scrolls:
        return None
    total = free + incoming
    for parent in sorted(scrolls):
        for required in REQUIREMENTS.get(parent, ()):
            if required <= total:
                return parent, required
    return None


def lock_plan(stock, column, seeds, scrolls, demand, target):
    """Simulate the single click *before* its lock and the entire subsequent bulk click."""
    unlocked = {i: v.names for i, v in stock.items() if v.names and not v.locked}
    locks = []
    # A dimmed part can be either a protected personal item or an earlier bulk buy.
    # Only count it as a lock after every possible script slot for that part is safe.
    if column.owned:
        anchor = min(column.owned, key=lambda p: sum(p in names for names in unlocked.values()))
        for i in list(unlocked):
            if anchor in unlocked[i]:
                locks.append(i)
                del unlocked[i]
    pending = column.missing
    steps = []
    for seed in seeds:
        pending[seed.name] -= 1
        steps.append((Counter([seed.name]), scrolls))
    steps.append((+pending, scrolls | {target}))
    for incoming, active in steps:
        while True:
            free = Counter(n for names in unlocked.values() for n in names)
            risk = conflict(free, incoming, active)
            if not risk:
                break
            _, required = risk
            choices = [i for i, names in unlocked.items() if names & required.keys()]
            if not choices:
                return None
            i = max(choices, key=lambda j: max((demand[n], len(USES[n]), -j)
                                               for n in unlocked[j] if n in required))
            locks.append(i)
            del unlocked[i]
    return tuple(locks)


def plans(reading, columns, protected, stock, pending, follow):
    demand = Counter(n for col in columns for n in set(col.parts))
    scrolls = {v.scroll for v in stock.values() if v.scroll}
    scrolls.update(key(o.name) for o in reading.offers if o.name and o.recipe_owned)
    options = []
    for col in columns:
        offer = reading.offers[col.index]
        if offer.is_shard:
            if offer.reason(reading.gold) != "Доступен" or offer.recipe_owned:
                continue
            try:
                slots = purchase_slots(offer, set(protected) | stock.keys())
            except ValueError:
                continue
            options.append(Plan(col, slots, (), (), (False, col.index in pending, False, 0)))
            continue
        offer = replace(offer, parts=len(col.parts))
        if (offer.pinned is not False or not offer.enabled or not 0 <= offer.price < reading.gold
                or (offer.price == 0 and (col.missing or not offer.needs_scroll_click))):
            continue
        try:
            slots = purchase_slots(offer, set(protected) | stock.keys())
        except ValueError:
            continue
        visible = sorted((r for r in col.rows if not r.owned),
                         key=lambda r: (demand[r.name], len(USES[r.name])), reverse=True)
        target = key(offer.name)
        # has_recipe only determines how the scroll is bought. Even a free
        # scroll must be present before an intermediate pair could combine.
        for count in range(0 if col.owned else 1, len(visible)+1):
            found = False
            for seeds in combinations(visible, count):
                locks = lock_plan(stock, col, seeds, scrolls, demand, target)
                if locks is None:
                    continue
                shared = max(demand[n] for n in col.parts)
                uses = max(len(USES[n]) for n in col.parts)
                priority = (
                    col.index == follow and bool(col.owned), col.index in pending,
                    bool(col.owned), shared, uses,
                    demand[seeds[0].name] if seeds else 0, len(USES[seeds[0].name]) if seeds else 0,
                    sum(len(USES[n]) for n in set(col.parts)), -len(locks), -offer.price, -col.index)
                options.append(Plan(col, slots, locks, seeds, priority))
                found = True
            if found:
                break
    return sorted(options, key=lambda p: p.priority, reverse=True)


def keep_slots(stock, columns, unresolved=()):
    needed = {p for c in columns for p in c.parts}
    for name in unresolved:
        for parts in VARIANTS.get(key(name), ()):
            needed.update(parts)
    return {i for i, part in stock.items() if part.names & needed}
