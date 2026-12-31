"""Справочник прямых компонентов. Цены и порядок строк лавки не определяет."""
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
BASE = json.loads((DATA / "items_742.json").read_text(encoding="utf-8"))["items"]
EVENT = json.loads((DATA / "midway.json").read_text(encoding="utf-8"))
SPECIAL = {**EVENT["antiques"], **EVENT["intermediates"], **EVENT["level_upgrades"]}


def key(name):
    return " ".join(name.replace("’", "'").casefold().split())


_BASE_INDEX = {key(title): entry for title, entry in BASE.items()}
# Event variants (Khanda and Trident) take precedence only in the custom shop.
_SHOP_INDEX = {**_BASE_INDEX, **{key(title): entry for title, entry in SPECIAL.items()}}


def recipes(name, midway=True):
    entry = (_SHOP_INDEX if midway else _BASE_INDEX).get(key(name))
    return entry["recipes"] if entry and not entry.get("inferred") else []


@lru_cache(maxsize=512)
def suggestion(name):
    """При разных размерах сборок не угадывать число занятых ячеек."""
    variants = recipes(name)
    sizes = {len(r["parts"]) for r in variants}
    flags = {r["has_recipe"] for r in variants}
    return (next(iter(sizes)) if len(sizes) == 1 else None,
            next(iter(flags)) if len(flags) == 1 else None)
