"""Recognise shop commands in the area around a single inventory slot."""
from functools import cached_property, lru_cache
from math import ceil

import numpy as np

from .inventory import STASH, slot_point
from .vision import HUD_TEMPLATES


def menu_box(slot, dx=0):
    x, y = slot_point(slot, dx)
    return x-242, y-210, min(x+230, 1920), min(y+150, 1080)


@lru_cache(maxsize=4)
def _template(name):
    label = HUD_TEMPLATES[name]
    ink = tuple(map(tuple, np.argwhere(label > 85)[::7].tolist()))
    return label, ink, (label ** 2).sum()


def _correlation(rgb_sums, name):
    # Only convert the shortlisted patches to float, not the entire menu.
    label, _, energy = _template(name)
    centered = rgb_sums / 3.0
    centered -= centered.mean(axis=(-2, -1), keepdims=True)
    norm = np.sqrt(np.einsum("...ij,...ij->...", centered, centered) * energy)
    return np.einsum("...ij,ij->...", centered, label) / np.maximum(norm, 1)


def _votes(zone, shape, ink):
    """For every origin, count bright pixels at the template's ink offsets."""
    height, width = shape
    stride = zone.shape[1]
    # Eight independent byte counters per word. Use wider counters for any
    # future templates with enough samples to overflow a byte.
    if len(ink) > 255:
        counts = np.zeros(shape, dtype=np.uint16)
        for row, col in ink:
            counts += zone[row:row+height, col:col+width] > 3*115
        return counts
    # Pad by one row and one partial word so every shifted add is contiguous.
    # The right-hand tails spanning two rows are discarded after summation.
    size = height * stride
    words = np.zeros((size + 7) // 8, dtype=np.uint64)
    bright = np.zeros(zone.size + stride + 7, dtype=np.uint8)
    np.greater(zone, 3*115, out=bright[:zone.size].reshape(zone.shape))
    for row, col in ink:
        start = row * stride + col
        words += bright[start:start+words.nbytes].view(np.uint64)
    return words.view(np.uint8)[:size].reshape(height, stride)[:, :width]


def _find_anchor(zone, name):
    label, ink, _ = _template(name)
    height, width = label.shape
    if zone.shape[0] < height or zone.shape[1] < width:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(zone, label.shape)
    votes = _votes(zone, windows.shape[:2], ink)
    candidates = votes >= ceil(.68 * len(ink))
    for row, col in ((0,0), (0,width//2), (15,10), (15,3*width//4), (0,width-1)):
        candidates &= windows[:, :, row, col] < 3*110
    indices = np.flatnonzero(candidates)
    if not 0 < indices.size <= 350:
        return None
    rows, cols = divmod(indices, candidates.shape[1])
    scores = _correlation(windows[rows, cols], name)
    if np.count_nonzero(scores >= .8) != 1:
        return None
    best = scores.argmax()
    return int(rows[best]), int(cols[best])


class MenuFrame:
    """Share the inventory header only between commands in the very same frame."""

    def __init__(self, a, slot, dx=0, *, cropped=False):
        self.x, self.y, right, bottom = menu_box(slot, dx)
        area = a if cropped else a[self.y:bottom, self.x:right]
        self.stash = slot in STASH
        # Preserve exact mean thresholds by comparing RGB sums to 3 * threshold.
        self.zone = np.add(area[:, :, 0], area[:, :, 1], dtype=np.uint16)
        self.zone += area[:, :, 2]

    @cached_property
    def header(self):
        return _find_anchor(self.zone, "header")

    def target(self, command):
        # Stash menus can flip sides and have a different number of rows.
        anchor = _find_anchor(self.zone, command) if self.stash else self.header
        if anchor is None:
            return None
        row, col = anchor
        if self.stash:
            # Do not accept «Включить сборку» inside «Отключить сборку».
            if col < 7 or self.zone[row:row+16, col-7:col].max() > 3*125:
                return None
        else:
            row += 80 if command == "sell" else 40
        height, width = HUD_TEMPLATES[command].shape
        crop = self.zone[row:row+height, col:col+width]
        if crop.shape != (height, width) or np.percentile(crop / 3.0, 95) < 140:
            return None
        if _correlation(crop, command) < .82:
            return None
        return self.x + col + width//2, self.y + row + 8


def menu_target(a, slot, command, dx=0, *, cropped=False):
    return MenuFrame(a, slot, dx, cropped=cropped).target(command)


def menu_highlighted(a, point):
    x, y = point
    # The hovered row in the 1080p HUD is grey-blue, the other rows almost black.
    color = np.median(a[y-10:y+10, x-15:x+45], axis=(0, 1))
    return np.max(np.abs(color - (72, 79, 92))) < 23
